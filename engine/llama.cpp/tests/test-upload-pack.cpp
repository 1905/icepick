// The small inputs of a graph go to the device in one job (one-upload).
// The loop of the kernels writes every word once and nothing next to it. Graphs with inputs of many sizes, whose host memory is
// overwritten as soon as the graph is queued, give the expected values: on a device with lazy queues and on every GPU.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "lazy-device.h"

#include "../ggml/src/ggml-cuda/upload-pack.h"
#include "../ggml/src/ggml-sched-inputs.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool test_copy() {
    std::mt19937 rng(1);
    for (int round = 0; round < 3000; ++round) {
        const uint32_t n_items = 1 + rng() % GGML_UPLOAD_PACK_MAX_ITEMS;

        ggml_upload_pack_list list;
        memset(&list, 0, sizeof(list));

        std::vector<std::vector<uint32_t>> dst(n_items);
        std::vector<uint32_t> words;
        for (uint32_t i = 0; i < n_items; ++i) {
            const uint32_t n = 1 + rng() % (round % 3 == 0 ? 2 : round % 3 == 1 ? 70 : 2000);
            dst[i].assign(n + 2, 0xdeadbeef); // a word on each side that must stay
            list.items[i] = { dst[i].data() + 1, (uint32_t) words.size(), n };
            for (uint32_t k = 0; k < n; ++k) {
                words.push_back((uint32_t) rng() | 1);
            }
        }
        list.n_words = (uint32_t) words.size();
        list.n_items = n_items;

        // the threads of the kernels, in a random order
        const uint32_t n_blocks = words.size() <= GGML_UPLOAD_PACK_INLINE_WORDS ? 1 : std::min<uint32_t>(64, (list.n_words + 511)/512);
        const uint32_t stride   = 256*n_blocks;
        std::vector<uint32_t> order(stride);
        for (uint32_t i = 0; i < stride; ++i) {
            order[i] = i;
        }
        std::shuffle(order.begin(), order.end(), rng);
        for (uint32_t first : order) {
            ggml_upload_pack_copy(list, words.data(), first, stride);
        }

        for (uint32_t i = 0; i < n_items; ++i) {
            const uint32_t n = list.items[i].n;
            if (dst[i][0] != 0xdeadbeef || dst[i][n + 1] != 0xdeadbeef || memcmp(dst[i].data() + 1, words.data() + list.items[i].begin, n*sizeof(uint32_t)) != 0) {
                printf("round %d: item %u of %u is wrong\n", round, i, n_items);
                return false;
            }
        }
    }
    printf("copy loop: OK\n");
    return true;
}

// graphs in the queue one behind the other: out += sum of the inputs, each input at its own place
static bool test_sched(ggml_backend_dev_t dev, bool ahead) {
    ggml_backend_ptr gpu(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
    ggml_backend_t backends[] = { gpu.get(), cpu.get() };

    std::mt19937 rng(2);
    const std::vector<std::vector<int64_t>> cases = {
        { 1, 2 }, { 1, 1, 1, 3, 4, 2, 5, 256, 32, 64, 3, 1 }, { 6144, 3, 1, 1, 9, 6144, 6, 4, 4, 2, 12, 6, 6, 64, 96, 256, 9, 3 },
        { 10240, 5, 1, 1, 15, 10240 }, { 133120, 65, 1, 1, 195, 16384, 16385 }, { 832 }, { 800, 32 }, { 800, 33 }, std::vector<int64_t>(40, 7),
    };
    for (size_t c = 0; c < cases.size(); ++c) {
        const auto & sizes = cases[c];
        int64_t n_all = 0;
        for (int64_t n : sizes) {
            n_all += n;
        }
        const int n_graphs = 24; // more than the slots of the ring

        ggml_context_ptr ctx_out(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * out = ggml_new_tensor_2d(ctx_out.get(), GGML_TYPE_F32, n_all, n_graphs);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx_out.get(), gpu.get()));

        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 512, false, false));
        ggml_backend_sched_set_async_inputs(sched.get(), true);
        ggml_backend_sched_set_ahead(sched.get(), ahead);

        std::vector<float> want(n_all*n_graphs);
        for (int g = 0; g < n_graphs; ++g) {
            ggml_context_ptr ctx(ggml_init({ 256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            std::vector<ggml_tensor *> inputs;
            int64_t offs = 0;
            for (int64_t n : sizes) {
                ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
                ggml_set_input(x);
                inputs.push_back(x);
                ggml_tensor * dst = ggml_view_1d(ctx.get(), out, n, g*out->nb[1] + offs*sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), ggml_add(ctx.get(), x, x), dst));
                offs += n;
            }
            ggml_backend_sched_reset(sched.get());
            for (ggml_tensor * x : inputs) {
                ggml_backend_sched_set_tensor_backend(sched.get(), x, cpu.get());
            }
            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                return false;
            }
            offs = 0;
            for (ggml_tensor * x : inputs) {
                std::vector<float> data(x->ne[0]);
                for (float & v : data) {
                    v = (float) (int) (rng() % 100000);
                }
                ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
                for (size_t i = 0; i < data.size(); ++i) {
                    want[g*n_all + offs + i] = 2*data[i];
                }
                offs += x->ne[0];
            }
            if (ggml_backend_sched_graph_compute_async(sched.get(), gf) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        ggml_backend_sched_synchronize(sched.get());
        std::vector<float> have(want.size());
        ggml_backend_tensor_get(out, have.data(), 0, have.size()*sizeof(float));
        size_t n_diff = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            n_diff += memcmp(&want[i], &have[i], sizeof(float)) != 0;
        }
        printf("%s, %s, %2zu inputs, %6d values in %d graphs: %zu different\n", ggml_backend_dev_name(dev), ahead ? "ahead " : "behind", sizes.size(), (int) n_all, n_graphs, n_diff);
        if (n_diff > 0) {
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();

    bool ok = test_copy();

    // the scheduler part also without a GPU
    ok = test_sched(&lazy::device, false) && ok;
    ok = test_sched(&lazy::device, true)  && ok;
    if (lazy::count.n_packed == 0 && !icepick_off("one-upload")) {
        printf("no upload was packed\n");
        ok = false;
    }

    int n_gpu = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        n_gpu++;
        ok = test_sched(dev, false) && ok;
        ok = test_sched(dev, true)  && ok;
    }
    printf("%d GPUs, %s\n", n_gpu, ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
