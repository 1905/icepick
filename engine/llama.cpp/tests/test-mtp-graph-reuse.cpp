// The rounds of MTP speculative decoding alternate between graphs with and without outputs, and with the graphs of the
// target context that shares the compute buffers. The number of rows changes with the length of the drafts. All graphs of the
// row counts that come back must stay allocated, and reuse must not change a bit.

#include "common.h"
#include "tiny-qwen4exp.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-cuda/graph-mode.h"
#include "../ggml/src/ggml-impl.h"
#include "../src/llama-context.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

// the graph cache of ggml-cuda without a GPU: the CPU backend counts what ggml-cuda would do with each graph
namespace cuda_model {
struct cached_graph {
    uint64_t uid             = 0;
    bool     warmup_complete = false;
    bool     has_instances   = false;
};

static std::map<std::pair<ggml_backend_t, const ggml_tensor *>, cached_graph> graphs;
static int n_modes[3] = {}; // since the last reset, by ggml_cuda_graph_mode
static ggml_status (*compute)(ggml_backend_t, ggml_cgraph *) = nullptr;

static ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto & graph = graphs[{ backend, cgraph->nodes[0] }];
    const bool changed = cgraph->uid == 0 || cgraph->uid != graph.uid;
    graph.uid = cgraph->uid;

    const auto mode = ggml_cuda_graph_next_mode(graph.warmup_complete, changed, graph.has_instances, cgraph->keep);
    graph.has_instances |= mode == GGML_CUDA_GRAPH_CAPTURE;
    n_modes[mode]++;

    return compute(backend, cgraph);
}

static void install(llama_context * ctx) {
    ggml_backend_t backend = ggml_backend_sched_get_backend(ctx->get_sched(), 0);
    compute = backend->iface.graph_compute;
    backend->iface.graph_compute = graph_compute;
}
}

// longer drafts are copies: they need no pass of the MTP context, and a raised rollback window
static constexpr int N_DRAFT_MAX = 4;

struct run_result {
    std::vector<float> out;  // logits and hidden rows of all rounds
    int32_t n_reused    = 0; // of both contexts, in the whole run
    int     n_known     = 0; // batches with a row count that the context has seen since its last reservation
    int     n_known_new = 0; // the ones that follow a batch with another row count
    int     n_rebuilt   = 0; // the ones whose graph was built again

    // what ggml-cuda would do
    int     n_known_not_replayed = 0; // graphs of known row counts that are captured, or launched job by job
    int     n_new_captured       = 0; // graphs of new row counts that are captured at the first time
    int     n_new_direct         = 0;
};

static bool run(llama_model * model, uint32_t n_seq_max, bool reuse, run_result & res) {
    // read when a context is created
    if (reuse) {
        unsetenv("LLAMA_GRAPH_REUSE_DISABLE");
    } else {
        setenv("LLAMA_GRAPH_REUSE_DISABLE", "1", 1);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256*n_seq_max;
    cp.n_batch         = 72;
    cp.n_ubatch        = 72;
    cp.n_seq_max       = n_seq_max;
    cp.n_rs_seq        = 16;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.no_perf         = false;
    llama_context_ptr tgt(llama_init_from_model(model, cp));

    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = tgt.get();
    cp.n_rs_seq  = 0; // the MTP layer has no recurrent state
    llama_context_ptr mtp(llama_init_from_model(model, cp));
    if (!tgt || !mtp) {
        fprintf(stderr, "failed to create the contexts\n");
        return false;
    }
    llama_set_embeddings_nextn(tgt.get(), true, /*masked =*/ false);
    llama_set_embeddings_nextn(mtp.get(), true, /*masked =*/ true);
    llama_set_rs_window(tgt.get(), N_DRAFT_MAX);
    cuda_model::graphs.clear();
    cuda_model::install(tgt.get());
    cuda_model::install(mtp.get());

    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h(64*N_EMBD*N_HC);
    for (float & v : h) {
        v = dist(gen);
    }

    const auto keep = [&](const float * p, size_t n) { res.out.insert(res.out.end(), p, p + n); };

    const auto decode_mtp = [&](llama_pos pos, int n, bool output) {
        common_batch batch(mtp.get());
        for (int i = 0; i < n; ++i) {
            const int32_t idx = batch.add((pos + i)*7 % N_VOC, pos + i, 0, output);
            batch.set_embd_state(idx, { h.data() + (size_t) ((pos + i) % 64)*N_EMBD*N_HC, 1, (size_t) N_EMBD*N_HC });
        }
        if (llama_process(mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        for (int i = 0; output && i < n; ++i) {
            keep(llama_get_logits_ith(mtp.get(), i), N_VOC);
            keep(llama_get_embeddings_nextn_ith(mtp.get(), i), N_EMBD*N_HC);
        }
        return true;
    };

    const auto decode_tgt = [&](llama_pos pos, int n) {
        common_batch batch(tgt.get());
        for (int i = 0; i < n; ++i) {
            batch.add((pos + i)*7 % N_VOC, pos + i, 0, true);
        }
        if (llama_process(tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            keep(llama_get_logits_ith(tgt.get(), i), N_VOC);
        }
        return true;
    };

    llama_pos pos = 16;
    if (!decode_tgt(0, pos) || !decode_mtp(0, pos, false)) {
        fprintf(stderr, "failed to decode the prompt\n");
        return false;
    }

    // the drafts since the last reservation: their graphs, and the ones of the batches that verify them, must still be allocated
    // after a copy the target can have more pending inputs than usual, and a graph that reads them
    std::set<std::pair<int, bool>> known;
    int                            n_prev = 0;
    int                            n_pend = 0;

    const auto n_reused = [](const llama_context_ptr & ctx) { return llama_perf_context(ctx.get()).n_reused; };

    // the reused graphs are counted for each batch, a hit elsewhere must not hide a missed one
    const auto count = [&](const char * what, int n_rows, int n_passes, int n_hits) {
        res.n_known     += n_passes;
        res.n_known_new += n_rows != n_prev ? n_passes : 0;
        res.n_rebuilt   += n_passes - n_hits;
        if (reuse && n_hits != n_passes) {
            fprintf(stderr, "%s with %d rows after %d rows: %d of %d graphs were built again\n", what, n_rows, n_prev, n_passes - n_hits, n_passes);
        }
    };

    const auto round = [&](int n_draft) {
        const int32_t n_tgt = n_reused(tgt);
        const int32_t n_mtp = n_reused(mtp);
        std::fill(std::begin(cuda_model::n_modes), std::end(cuda_model::n_modes), 0);
        const int n_passes = n_draft > N_DRAFT_MAX ? 0 : n_draft;
        for (int i = 0; i < n_passes; ++i) {
            if (!decode_mtp(pos + i, 1, true)) {
                fprintf(stderr, "failed to draft\n");
                return false;
            }
        }
        llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);

        // verify, then the catch-up without outputs, which is still queued when the next round starts
        llama_set_rs_window(tgt.get(), n_draft > N_DRAFT_MAX ? 16 : N_DRAFT_MAX);
        if (!decode_tgt(pos, n_draft + 1) || !decode_mtp(pos, n_draft + 1, false)) {
            fprintf(stderr, "failed to verify\n");
            return false;
        }
        if (!known.insert({ n_draft, n_pend > N_DRAFT_MAX + 1 }).second) {
            count("target", n_draft + 1, 1,           n_reused(tgt) - n_tgt);
            count("MTP",    n_draft + 1, n_passes + 1, n_reused(mtp) - n_mtp);
            res.n_known_not_replayed += cuda_model::n_modes[GGML_CUDA_GRAPH_CAPTURE] + cuda_model::n_modes[GGML_CUDA_GRAPH_DIRECT];
        } else {
            res.n_new_captured += cuda_model::n_modes[GGML_CUDA_GRAPH_CAPTURE];
            res.n_new_direct   += cuda_model::n_modes[GGML_CUDA_GRAPH_DIRECT];
        }
        n_prev = n_draft + 1;

        n_pend = 1 + (int) (gen() % (n_draft + 1));
        pos += n_pend;
        if (!llama_memory_seq_rm(llama_get_memory(tgt.get()), 0, pos, -1) || !llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1)) {
            fprintf(stderr, "failed to roll back\n");
            return false;
        }
        return true;
    };
    const auto rounds = [&](const std::vector<int> & lengths) {
        return std::all_of(lengths.begin(), lengths.end(), round);
    };

    // the draft length changes, and so does the number of accepted tokens
    if (!rounds({ 2, 2, 2, 2, 1, 1, 1, 4, 4, 4, 2, 2, 4, 2, 4, 2, 2 })) {
        return false;
    }

    // batches of neither shape: a long one without outputs, and one with several outputs
    if (!decode_tgt(pos, 24) || !decode_mtp(pos, 24, false)) {
        fprintf(stderr, "failed to decode a long batch\n");
        return false;
    }
    pos += 24;
    if (!decode_mtp(pos, 24, true)) {
        fprintf(stderr, "failed to decode a batch with many outputs\n");
        return false;
    }
    llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);

    // two sequences: fewer tokens, but the input with one entry for each sequence grows, and no node of the MTP graph reads it
    if (n_seq_max == 2) {
        common_batch batch(mtp.get());
        for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
            const int32_t idx = batch.add(1, seq_id == 0 ? pos : 0, seq_id, true);
            batch.set_embd_state(idx, { h.data(), 1, (size_t) N_EMBD*N_HC });
        }
        if (llama_process(mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "failed to decode two sequences\n");
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            keep(llama_get_logits_ith(mtp.get(), i), N_VOC);
        }
        llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);
        llama_memory_seq_rm(llama_get_memory(mtp.get()), 1, -1,  -1);
    }

    if (!rounds({ 2, 2, 4, 2 })) {
        return false;
    }

    // an aborted decode of each kind
    for (const bool output : { true, false }) {
        llama_set_abort_callback(mtp.get(), [](void *) { return true; }, nullptr);
        const bool ok = decode_mtp(pos, output ? 1 : 3, output);
        llama_set_abort_callback(mtp.get(), nullptr, nullptr);
        if (ok) {
            fprintf(stderr, "the decode was not aborted\n");
            return false;
        }
        llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);
        if (!rounds({ 2, 2 })) {
            return false;
        }
    }

    // a new reservation, by the draft context and by the target that shares the compute buffers
    for (llama_context * ctx : { mtp.get(), tgt.get() }) {
        const bool masked = ctx == mtp.get();
        llama_set_embeddings_nextn(ctx, true, !masked);
        llama_set_embeddings_nextn(ctx, true, masked);
        known.clear();
        if (!rounds({ 2, 4, 2, 4 })) {
            return false;
        }
    }

    // a new text
    const auto restart = [&]() {
        llama_set_rs_window(tgt.get(), N_DRAFT_MAX);
        llama_memory_clear(llama_get_memory(tgt.get()), true);
        llama_memory_clear(llama_get_memory(mtp.get()), true);
        if (!decode_tgt(0, 8) || !decode_mtp(0, 8, false)) {
            fprintf(stderr, "failed to decode the prompt again\n");
            return false;
        }
        pos    = 8;
        n_pend = 0;
        return true;
    };

    // copies between the drafts, the target takes their refused tokens back without a checkpoint
    if (!restart()) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (!rounds({ 2, 8, 2, 2, 4, 8, 4, 4 })) {
            return false;
        }
    }

    // the row counts of short and long drafts, then more of them than a context keeps graphs for
    const std::vector<int> few  = { 1, 2, 3, 4, 5, 9, 17, 25, 33, 65 };
    const std::vector<int> many = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    for (int i_pass = 0; i_pass < 5; ++i_pass) {
        const std::vector<int> & sizes = i_pass < 3 ? few : many;

        if (!restart()) {
            return false;
        }
        for (const int n : sizes) {
            const int32_t n_tgt = n_reused(tgt);
            const int32_t n_mtp = n_reused(mtp);
            if (!decode_tgt(pos, n) || !decode_mtp(pos, n, false)) {
                fprintf(stderr, "failed to decode %d rows\n", n);
                return false;
            }
            if (i_pass == 1 || i_pass == 2) {
                count("target", n, 1, n_reused(tgt) - n_tgt);
                count("MTP",    n, 1, n_reused(mtp) - n_mtp);
            }
            n_prev = n;
            pos += n;
        }
    }

    llama_synchronize(mtp.get());
    res.n_reused = n_reused(tgt) + n_reused(mtp);
    return true;
}

// { graph changed, has instances, keep } -> mode, with the state of the warmup from line to line
static bool test_mode() {
    const auto D = GGML_CUDA_GRAPH_DIRECT;
    const auto C = GGML_CUDA_GRAPH_CAPTURE;
    const auto R = GGML_CUDA_GRAPH_REPLAY;
    struct step { bool changed; bool has_instances; bool keep; ggml_cuda_graph_mode mode; };
    const std::vector<std::vector<step>> cases = {
        // launched, captured, replayed, and the same again after a change
        { { 1, 0, 0, D }, { 0, 0, 0, C }, { 0, 1, 0, R }, { 1, 1, 0, D }, { 1, 1, 0, D }, { 0, 1, 0, C }, { 0, 1, 0, R } },
        // kept: captured at once, also after a change and after the instances were dropped
        { { 1, 0, 1, C }, { 0, 1, 1, R }, { 1, 1, 1, C }, { 0, 1, 1, R }, { 0, 0, 1, C } },
        // not kept in between: the instances are older than the last graph, so an unchanged graph must not replay them
        { { 1, 0, 1, C }, { 1, 1, 0, D }, { 0, 1, 1, C }, { 0, 1, 1, R } },
    };
    for (const auto & steps : cases) {
        bool warmup_complete = false;
        for (const auto & st : steps) {
            if (ggml_cuda_graph_next_mode(warmup_complete, st.changed, st.has_instances, st.keep) != st.mode) {
                return false;
            }
        }
    }
    return true;
}

int main() {
    if (!test_mode()) {
        fprintf(stderr, "wrong choice between launch, capture and replay\n");
        return 1;
    }

    common_init();
    llama_backend_init();

    llama_model_ptr model = tiny_qwen4exp_model();
    if (!model) {
        fprintf(stderr, "failed to create the model\n");
        return 1;
    }

    // with one sequence the graphs read only as many pending inputs as there can be
    for (const uint32_t n_seq_max : { 1u, 2u }) {
        run_result ref;
        run_result res;
        if (!run(model.get(), n_seq_max, false, ref) || !run(model.get(), n_seq_max, true, res)) {
            return 1;
        }

        printf("%s: %u sequences, %d batches with a known row count, %d of them after another row count: %d graphs built again (without reuse: %d)\n", __func__, n_seq_max,
                res.n_known, res.n_known_new, res.n_rebuilt, ref.n_rebuilt);

        printf("%s: with CUDA graphs, known row counts: %d not replayed, new ones: %d captured, %d launched job by job\n", __func__,
                res.n_known_not_replayed, res.n_new_captured, res.n_new_direct);

        if (ref.n_reused != 0) {
            fprintf(stderr, "the reference run reused a graph\n");
            return 1;
        }
        if (res.n_known_new == 0 || res.n_rebuilt != 0) {
            fprintf(stderr, "a graph was built again although its row count is known\n");
            return 1;
        }
        if (res.n_known_not_replayed != 0 || res.n_new_captured == 0 || res.n_new_direct != 0) {
            fprintf(stderr, "a known row count must be replayed, and a new one captured at once\n");
            return 1;
        }
        if (ref.out.size() != res.out.size() || std::memcmp(ref.out.data(), res.out.data(), ref.out.size()*sizeof(float)) != 0) {
            fprintf(stderr, "graph reuse changed the outputs\n");
            return 1;
        }

        printf("%s: OK, %zu values are identical\n", __func__, ref.out.size());
    }
    llama_backend_free();
    return 0;
}
