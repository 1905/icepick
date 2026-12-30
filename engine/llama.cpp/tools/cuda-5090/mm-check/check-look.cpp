// flash_attn_ext_f16 against flash_attn_balance_plan + flash_attn_ext_f16_balanced on random lists of old words: the same results and
// the same open edges for the job behind it, and every piece computed once. The blocks run one after the other in random order, so
// that no worker takes everything each one stops after a few pieces.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

static int look_limit;
#define FATTN_BAL_STOP(n_done) ((n_done) >= look_limit)
#include "fattn-balanced-kernel.cuh"
#include "exact.h"

// all extern shared arrays begin at the same address
extern "C" { alignas(16) int tile_store[16*1024]; }
extern half2 tile_Q[16*1024]           __attribute__((alias("tile_store")));
extern int   fattn_bal_shared[16*1024] __attribute__((alias("tile_store")));
char * emu_shared = (char *) tile_store;

// picks: blocks of 4 old words that each of the 8 words of a group sees, out of n_kv/4
static bool check(int n_groups, int n_kv, int n_res, int picks, int n_blocks, int n_sms, int limit, int seed) {
    constexpr int D = 256, NH = 16, NHK = 2, NT = 8;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    exact<float2>  q((size_t) D/2*NT*NH*n_groups);
    exact<half2>   k((size_t) D/2*n_kv*NHK), v(k.n);
    exact<half>    m((size_t) n_res*NT*n_groups);
    exact<int32_t> rows((size_t) n_res*n_groups);
    exact<int>     kv_max(n_groups);
    for (size_t i = 0; i < 2*q.n; ++i) ((float *) q.p)[i] = dist(rng)*0.5f;
    for (size_t i = 0; i < 2*k.n; ++i) { ((half *) k.p)[i] = __float2half(dist(rng)*0.5f); ((half *) v.p)[i] = __float2half(dist(rng)); }
    for (int g = 0; g < n_groups; ++g) {
        std::vector<unsigned> who(n_kv/4, 0);
        for (int t = 0; t < NT; ++t) for (int p = 0; p < picks*(g + 1)/n_groups; ++p) who[rng() % who.size()] |= 1u << t; // lists of different lengths
        int n = 0;
        const auto put = [&](int cell, unsigned by) {
            rows.p[(size_t) g*n_res + n] = cell;
            for (int t = 0; t < NT; ++t) m.p[((size_t) g*NT + t)*n_res + n] = __float2half(by >> t & 1 ? 0.0f : -INFINITY);
            n++;
        };
        for (size_t p = 0; p < who.size(); ++p) if (who[p] && n + 4 <= n_res) for (int i = 0; i < 4; ++i) put(4*p + i, who[p]);
        kv_max.p[g] = std::min(n_res, (n + 255)/256*256);
        while (n < n_res) put(-1, 0);
    }

    // as in ggml_cuda_flash_attn_ext_mma_f16_case_impl
    constexpr int nbatch = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, 64), K2 = ggml_cuda_fattn_mma_get_nbatch_K2(D, D, 64), V2 = ggml_cuda_fattn_mma_get_nbatch_V2(D, D, 64);
    constexpr bool swz = ggml_cuda_fattn_mma_get_swizzled(D, D, 64);
    constexpr int threads = ggml_cuda_fattn_mma_get_nthreads(D, D, 64);
    const size_t shared = std::max<size_t>(std::max<size_t>(threads/32*16*(ggml_cuda_fattn_mma_get_nbatch_combine(D, D, 64) + 4)*4, 64*(D/2 + 4)*4),
        nbatch*(K2 + V2 + (swz ? 0 : 8))*4 + NT*(nbatch/2 + 4)*4);
    if (shared > sizeof(tile_store)) { printf("too much shared memory\n"); return false; }

    exact<float>  d1((size_t) D*NH*NT*n_groups), d2(d1.n);
    exact<float2> e1((size_t) n_blocks*64*(2 + D/2)), e2(e1.n);
    memset(d1.p, 0x11, d1.n*4); memset(e1.p, 0x11, e1.n*8); memset(d2.p, 0x11, d2.n*4); memset(e2.p, 0x11, e2.n*8);
    emu_launch({ (unsigned) n_blocks, 1, 1 }, { 32, threads/32, 1 }, shared, [&]() {
        flash_attn_ext_f16<D, D, 8, 8, false, false, false, false, GGML_TYPE_F16, GGML_TYPE_F16>(
            q.p, (const char *) k.p, (const char *) v.p, m.p, nullptr, kv_max.p, rows.p, d1.p, e1.p,
            1.0f/16.0f, 0.0f, 1.0f, 1.0f, 16, 0.0f,
            D, init_fastdiv_values(NT), NH, n_groups, D/2*NH, D/2, D/2*NH*NT,
            D, n_res, NHK, n_groups, D/2, D/2*n_kv, 0, D/2, D/2*n_kv, 0,
            NT, 1, n_groups, n_res, (int64_t) n_res*NT, (int64_t) n_res*NT, fattn_bias_indexed{});
    });

    // the ends of the lists, against the ones from above. A mask of zeros ends at its end, one without a word at 0
    exact<int> ends(n_groups + 2);
    exact<half> m2(m.n + 2*(size_t) n_res*NT);
    memcpy(m2.p, m.p, m.n*2);
    for (size_t i = 0; i < 2*(size_t) n_res*NT; ++i) m2.p[m.n + i] = __float2half(i < (size_t) n_res*NT ? 0.0f : -INFINITY);
    emu_launch({ (unsigned) n_groups + 2, 1, 1 }, { 512, 1, 1 }, 4, [&]() { flash_attn_balance_ends(m2.p, ends.p, n_res, NT, n_res, (int64_t) n_res*NT); });
    bool ends_ok = ends.p[n_groups] == n_res && ends.p[n_groups + 1] == 0;
    for (int g = 0; g < n_groups; ++g) ends_ok &= ends.p[g] == kv_max.p[g];
    if (!ends_ok) { printf("the ends of the lists are wrong\n"); return false; }

    exact<fattn_bal_plan> plan(1);
    memset(plan.p, 0x33, sizeof(fattn_bal_plan));
    fattn_bal_params p = {};
    p.Q = q.p; p.K = k.p; p.V = v.p; p.mask = m.p; p.KV_max = kv_max.p; p.KV_rows = rows.p; p.dst = d2.p; p.dst_meta = e2.p; p.plan = plan.p;
    p.scale = 1.0f/16.0f; p.ne01 = init_fastdiv_values(NT); p.ne02 = NH; p.ne12 = NHK; p.ne11 = n_res; p.gqa_ratio = NH/NHK; p.iter_z_gqa = 1;
    p.iter_k = n_res/nbatch; p.n_tiles = NHK*n_groups; p.n_blocks = n_blocks; p.nbatch_fa = nbatch; p.n_sms = n_sms;
    p.s01 = D/2*NH; p.s02 = D/2; p.s03 = D/2*NH*NT; p.s11 = p.s21 = D/2; p.s12 = p.s22 = D/2*n_kv; p.s31 = n_res; p.s33 = (int64_t) n_res*NT;
    const int per_block = (int64_t(p.iter_k)*p.n_tiles/n_blocks + p.iter_k)/p.iter_k + 1;
    if (n_blocks*per_block > FATTN_BAL_MAX_PIECES) { printf("too many pieces\n"); return false; }
    emu_launch({ 1, 1, 1 }, { 1024, 1, 1 }, (p.iter_k + 1)*4, [&]() { flash_attn_balance_plan(p, per_block); });

    bool sorted = true;
    int  prev = INT_MAX, longest = 0;
    int64_t steps = 0;
    for (int i = 0; i < plan.p->n_pieces; ++i) {
        fattn_bal_range r; r.set(p, plan.p->pieces[i]);
        const int l = r.live(p.iter_k);
        sorted &= l <= prev; prev = l; longest = std::max(longest, l); steps += r.kb0_stop - r.kb0_start;
    }
    emu_sms = n_sms; look_limit = limit;
    const int workers = 2*n_sms;
    emu_launch({ (unsigned) workers, 1, 1 }, { 32, threads/32, 1 }, shared, [&]() { flash_attn_ext_f16_balanced(p); });
    int taken = 0;
    for (int i = 0; i < plan.p->n_pieces; ++i) taken += plan.p->taken[i] == 1;

    size_t written = 0;
    for (size_t i = 0; i < d1.n; ++i) { uint32_t u; memcpy(&u, d2.p + i, 4); written += u != 0x11111111; }
    const bool whole = steps == int64_t(p.iter_k)*p.n_tiles, all = taken == plan.p->n_pieces, bits = !memcmp(d1.p, d2.p, d1.n*4) && !memcmp(e1.p, e2.p, e1.n*8);
    printf("%d groups, %4d places in a list, %2d blocks, %2d workers: %3d pieces, longest %2d steps, %d taken%s%s: %s\n", n_groups, n_res, n_blocks, workers, plan.p->n_pieces, longest, taken,
        sorted ? "" : ", NOT SORTED", whole ? "" : ", NOT ALL OF THE WORK", bits && all ? "same bits" : "DIFFERENT");
    return bits && all && sorted && whole && written > d1.n/2;
}

int main(int, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    return check(atoi(v[1]), atoi(v[2]), atoi(v[3]), atoi(v[4]), atoi(v[5]), atoi(v[6]), atoi(v[7]), atoi(v[8])) ? 0 : 1;
}
