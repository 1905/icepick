// gdn_chunks_prepare + gdn_chunks and gdn_single on random inputs: every bit of the output and of the state must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

namespace ggml_cuda_gated_delta_net_mma { alignas(128) unsigned char bytes[128*1024]; }
char * emu_shared = (char *) ggml_cuda_gated_delta_net_mma::bytes;

#include "gated-delta-net-mma.cu"
#include "gated_delta_net.cu"
using namespace ggml_cuda_gated_delta_net_mma;
#include "exact.h"

static bool check(int H, int H_k, int n, int seed, bool in_place) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    exact<float> q((size_t) D*H_k*n), k(q.n), v((size_t) D*H*n), g((size_t) H*n), beta(g.n), st((size_t) D*D*H);
    for (size_t i = 0; i < q.n; ++i) { q.p[i] = dist(rng)*0.3f; k.p[i] = dist(rng)*0.09f; }
    for (size_t i = 0; i < v.n; ++i) v.p[i] = dist(rng);
    for (size_t i = 0; i < g.n; ++i) { g.p[i] = -std::fabs(dist(rng))*0.02f; beta.p[i] = 1.0f/(1.0f + std::exp(-dist(rng))); }
    for (size_t i = 0; i < st.n; ++i) st.p[i] = dist(rng)*0.2f;

    exact<float> da(v.n), db(v.n), sa(st.n), sb(st.n);
    memcpy(sa.p, st.p, st.n*4); memcpy(sb.p, st.p, st.n*4);

    ggml_cuda_gdn_mma_args<float> a = {};
    a.q = q.p; a.k = k.p; a.v = v.p; a.g = g.p; a.beta = beta.p; a.H = H; a.H_k = H_k; a.n_tokens = n; a.n_seqs = 1; a.rq3 = 1;
    a.sq1 = D; a.sq2 = D*H_k; a.sq3 = a.sq2*n; a.sv1 = D; a.sv2 = D*H; a.sv3 = a.sv2*n; a.sb1 = 1; a.sb2 = H; a.sb3 = H*n;
    a.scale = 1.0f/sqrtf(128.0f); a.eligible = true;

    a.dst = da.p; a.state = in_place ? sa.p : st.p; a.state_out = sa.p;
    emu_launch({ (unsigned) H*4, 1, 1 }, { 32, 8, 1 }, sizeof(shared<16, 32>), [&]() { gdn_single<float, 16, 32, 1>(a); });

    const int n_chunks = (n + 15)/16;
    exact<gdn_chunk_qk> qk((size_t) n_chunks*H_k); exact<gdn_chunk_head> heads((size_t) n_chunks*H);
    a.dst = db.p; a.state = in_place ? sb.p : st.p; a.state_out = sb.p;
    emu_launch({ (unsigned) H_k, (unsigned) n_chunks, 1 }, { 32, 8, 1 }, sizeof(gdn_prepare_shared<2>), [&]() { gdn_chunks_prepare<2, false>(a, {}, qk.p, heads.p); });
    emu_launch({ (unsigned) H*4, 1, 1 }, { 32, 8, 1 }, sizeof(gdn_chunks_shared<32>), [&]() { gdn_chunks<32>(a, qk.p, heads.p); });

    size_t bad_out = 0, bad_state = 0; bool finite = true;
    for (size_t i = 0; i < da.n; ++i) { bad_out += memcmp(&da.p[i], &db.p[i], 4) != 0; finite &= std::isfinite(da.p[i]); }
    for (size_t i = 0; i < sa.n; ++i) bad_state += memcmp(&sa.p[i], &sb.p[i], 4) != 0;
    printf("%2d heads (%2d of q and k), %4d tokens, state %s: %s", H, H_k, n, in_place ? "in place" : "to a new place", bad_out + bad_state ? "DIFFERENT" : "same bits");
    if (bad_out + bad_state) printf(", %zu of %zu outputs, %zu of %zu state values", bad_out, da.n, bad_state, sa.n);
    if (!finite) printf(", NOT FINITE");
    printf("\n");
    return bad_out + bad_state == 0 && finite;
}

// The norms, the scaling, the gate and the sigmoid one after the other, then the prepare kernel, and the prepare kernel that
// does it all. gated_delta_net_cuda with a prologue has the same formulas as the single ops.
static bool check_inputs(int H, int H_k, int n, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const float eps = 1e-6f, qk_scale = 1.0f/sqrtf(128.0f);
    exact<float> q((size_t) D*H_k*n), k(q.n), v((size_t) D*H*n), alpha((size_t) H*n), logit(alpha.n), dt(H), sa(H);
    for (size_t i = 0; i < v.n; ++i) v.p[i] = dist(rng);
    for (size_t i = 0; i < q.n; ++i) { q.p[i] = dist(rng)*3.0f; k.p[i] = dist(rng)*0.5f; }
    for (int i = 0; i < D; ++i) q.p[5*D + i] = 0.0f; // a row of zeros
    for (size_t i = 0; i < alpha.n; ++i) { alpha.p[i] = dist(rng)*(i % 50 == 0 ? 30.0f : 2.0f); logit.p[i] = dist(rng)*3.0f; }
    for (int i = 0; i < H; ++i) { dt.p[i] = dist(rng); sa.p[i] = -std::fabs(dist(rng))*0.1f; }

    exact<float> q1(q.n), k1(k.n), g1(alpha.n), b1(alpha.n);
    emu_launch({ (unsigned) H_k*n, 1, 1 }, { 32, 1, 1 }, 16, [&]() {
        const size_t row = (size_t) blockIdx.x*D;
        for (auto io : { std::make_pair(q.p + row, q1.p + row), std::make_pair(k.p + row, k1.p + row) }) {
            const float s = gdn_rms_norm_scale(io.first, threadIdx.x, eps);
            for (int i = threadIdx.x; i < D; i += 32) { io.second[i] = s*io.first[i]; io.second[i] *= qk_scale; }
        }
    });
    for (size_t i = 0; i < alpha.n; ++i) {
        b1.p[i] = 1.0f/(1.0f + expf(-logit.p[i]));
        const float a = alpha.p[i] + dt.p[i % H];
        g1.p[i] = ((a > 20.0f) ? a : log1pf(expf(a)))*sa.p[i % H];
    }

    ggml_cuda_gdn_mma_args<float> a = {};
    a.v = v.p; a.H = H; a.H_k = H_k; a.n_tokens = n; a.n_seqs = 1; a.rq3 = 1; a.sq1 = D; a.sq2 = D*H_k; a.sv1 = D; a.sv2 = D*H; a.sb1 = 1; a.sb2 = H;
    a.scale = 1.0f/sqrtf(128.0f);
    const int n_chunks = (n + 15)/16;
    exact<gdn_chunk_qk> qka((size_t) n_chunks*H_k), qkb(qka.n); exact<gdn_chunk_head> ha((size_t) n_chunks*H), hb(ha.n);
    const emu_idx grid = { (unsigned) H_k, (unsigned) n_chunks, 1 };
    a.q = q1.p; a.k = k1.p; a.g = g1.p; a.beta = b1.p;
    emu_launch(grid, { 32, 8, 1 }, sizeof(gdn_prepare_shared<2>), [&]() { gdn_chunks_prepare<2, false>(a, {}, qka.p, ha.p); });
    a.q = q.p; a.k = k.p; a.g = alpha.p; a.beta = logit.p;
    // the first tokens go to other rows, with room between them
    const int np = std::min(n, 1 + (int) (rng() % 16));
    const size_t sk = D*H_k + 3, sv = D*H + 5, sg = H + 7;
    exact<float> pk((np - 1)*sk + D*H_k), pv((np - 1)*sv + D*H), pg((np - 1)*sg + H), pb(pg.n);
    for (auto * p : { &pk, &pv, &pg, &pb }) std::fill(p->p, p->p + p->n, -5.0f);
    const ggml_cuda_gdn_chunks_prologue pro = { eps, qk_scale, dt.p, sa.p, np, { pk.p, pv.p, pg.p, pb.p }, { (int64_t) sk, (int64_t) sv, (int64_t) sg, (int64_t) sg } };
    emu_launch(grid, { 32, 8, 1 }, sizeof(gdn_prepare_shared<2>), [&]() { gdn_chunks_prepare<2, true>(a, pro, qkb.p, hb.p); });
    size_t bad = 0;
    for (size_t i = 0; i < qka.n; ++i) bad += memcmp(&qka.p[i], &qkb.p[i], sizeof(gdn_chunk_qk)) != 0;
    for (size_t i = 0; i < ha.n; ++i)  bad += memcmp(&ha.p[i], &hb.p[i], offsetof(gdn_chunk_head, pad)) != 0;
    const auto rows = [&](const exact<float> & p, size_t stride, const exact<float> & x, int width) {
        for (size_t i = 0; i < p.n; ++i) {
            const size_t t = i / stride, c = i % stride;
            const float want = c < (size_t) width ? x.p[t*width + c] : -5.0f; // nothing is written between the rows
            bad += memcmp(&p.p[i], &want, 4) != 0;
        }
    };
    rows(pk, sk, k1, D*H_k); rows(pv, sv, v, D*H); rows(pg, sg, g1, H); rows(pb, sg, b1, H);
    printf("inputs of %2d heads (%2d of q and k), %4d tokens, %2d stored: %s\n", H, H_k, n, np, bad ? "DIFFERENT" : "same bits");
    return bad == 0;
}

int main(int, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (atoi(argv[5]) == 2) return check_inputs(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4])) ? 0 : 1;
    return check(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]) != 0) ? 0 : 1;
}
