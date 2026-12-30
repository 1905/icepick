// The down matmul of a mixer in parts (qwen4_prompt_down, then the sums in qwen4_prompt_lo) against mul_mat_q with its second job, on
// random matrices with 8,192 values per row: every bit of the scaled rows and of the int8 rows behind them must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

alignas(16) char   data_mmq_ring[16]; // not used
alignas(16) float4 data_qwen4_prompt[48*1024/16];
alignas(16) int    data_mul_mat_q[32*1024];
alignas(16) int    ids_dst_shared[1024];
char * emu_shared = (char *) data_qwen4_prompt;

static float __fmul_rn(float a, float b) { return a*b; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fadd_rz(float a, float b) { const double s = (double) a + b; const float f = (float) s; return std::fabs((double) f) > std::fabs(s) ? std::nextafterf(f, 0.0f) : f; }
static int   __float_as_int(float x) { int i; memcpy(&i, &x, 4); return i; }

#include "mmq.cuh"
#include "unary.cuh"
#include "qwen4-prompt-kernel.cuh"
#include "exact.h"
#include "old-way.h"

static bool check(int n_rows, int n, int K, int nsm, int seed) {
    std::mt19937 rng(seed);
    const int nb = K/32, ntj = (n + 127)/128, nti = (n_rows + 127)/128, ntiles = nti*ntj, niters = K/256;
    exact<block_q8_0>     x((size_t) n_rows*nb);
    exact<block_q8_1_mmq> y((size_t) n*(K/128) + 128 + 8);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.n; ++i) { x.p[i].d = __float2half(dist(rng)*0.01f); for (int k = 0; k < 32; ++k) x.p[i].qs[k] = (int8_t) (rng() % 255 - 127); }
    for (size_t i = 0; i < y.n; ++i) { for (int k = 0; k < 4; ++k) y.p[i].d4[k] = std::fabs(dist(rng))*0.02f; for (int k = 0; k < 128; ++k) y.p[i].qs[k] = (int8_t) (rng() % 255 - 127); }

    exact<float> a((size_t) n_rows*n);
    old_way(x.p, y.p, a.p, n_rows, n, K, nsm, n <= 128 ? best_width(n, n_rows % 128 != 0) : 128);

    // as qwen4_prompt_launch_down
    mmq_ring_split split;
    if (!mmq_ring_get_split(split, n_rows, n, K, nsm)) { printf("no split\n"); return false; }
    qwen4_prompt_down_params p = {};
    p.x = (const char *) x.p; p.y = y.p; p.n_rows = n_rows; p.n_tokens = n; p.nstages = K/128; p.row_bytes = nb*sizeof(block_q8_0);
    p.parts.ntj = ntj; p.parts.ntiles = ntiles;
    int blocks = 0, n_parts = 0, cuts = 0;
    for (int t = 0; t < ntiles; ++t) {
        p.parts.mask[t] = split.any ? split.mask[t] : 0; p.parts.first[t] = blocks;
        const int np = 1 + __builtin_popcount(p.parts.mask[t]);
        blocks += np*qwen4_prompt_down_tiles(std::min(128, n_rows - t/ntj*128))*qwen4_prompt_down_tiles(std::min(128, n - t%ntj*128));
        n_parts = std::max(n_parts, np); cuts += np - 1;
    }
    exact<float> data((size_t) n_parts*n*n_rows);
    memset(data.p, 0x3F, data.n*4);
    emu_shared = (char *) data_qwen4_prompt;
    p.parts.data = data.p;
    emu_launch({ (unsigned) blocks, 1, 1 }, { 32, 8, 1 }, 2*2*QWEN4_P_DOWN_TILE*MMQ_RING_STRIDE, [&]() { qwen4_prompt_down(p); });
    if (n > 64 && n <= 80) { // the tile of 80 columns has half as many blocks
        exact<float> mid(data.n);
        memset(mid.p, 0x3F, mid.n*4);
        qwen4_prompt_down_params q = p;
        q.parts.data = mid.p;
        int b = 0;
        for (int t = 0; t < ntiles; ++t) { q.parts.first[t] = b; b += (1 + __builtin_popcount(q.parts.mask[t]))*qwen4_prompt_down_tiles(std::min(128, n_rows - t/ntj*128)); }
        emu_launch({ (unsigned) b, 1, 1 }, { 32, 8, 1 }, 2*(QWEN4_P_DOWN_TILE + QWEN4_P_DOWN_MID)*MMQ_RING_STRIDE, [&]() { qwen4_prompt_down_mid(q); });
        size_t diff = 0;
        for (size_t i = 0; i < mid.n; ++i) diff += memcmp(&mid.p[i], &data.p[i], 4) != 0;
        printf("80 columns: %s; ", diff ? "DIFFERENT" : "same bits");
        if (diff) return false;
    }

    exact<float> lo1(a.n), lo2(a.n);
    exact<block_q8_1_mmq> r1((size_t) n*2), r2(r1.n);
    memset(r1.p, 0, r1.n*sizeof(block_q8_1_mmq)); memset(r2.p, 0, r2.n*sizeof(block_q8_1_mmq));
    if (n_rows < QWEN4_P_LO) { memset(lo1.p, 0x3F, lo1.n*4); memset(lo2.p, 0x3F, lo2.n*4); }
    for (int v = 0; v < 2 && n_rows >= QWEN4_P_LO; ++v) {
        qwen4_prompt_lo_params l = {};
        l.down = v ? nullptr : a.p; l.lo = v ? lo2.p : lo1.p; l.rows = v ? r2.p : r1.p; l.n_down = n_rows; l.n_tokens = n; l.s_down = l.s_lo = n_rows; l.scale = 0.25f; l.round_fast = true; l.parts = p.parts;
        emu_launch({ (unsigned) (n + 3)/4, 1, 1 }, { 256, 1, 1 }, 0, [&]() { qwen4_prompt_lo<true>(l); });
    }
    size_t bad = 0, zero = 0;
    for (size_t i = 0; i < a.n; ++i) { bad += memcmp(&lo1.p[i], &lo2.p[i], 4) != 0; zero += lo1.p[i] == 0.0f; }
    const bool rows = !memcmp(r1.p, r2.p, r1.n*sizeof(block_q8_1_mmq));
    int log2_rows = 0;
    while ((1 << log2_rows) < n_rows) ++log2_rows;
    if ((1 << log2_rows) == n_rows) { // the sum alone, for the small matrices
        exact<float> d(a.n);
        emu_launch({ (unsigned) ((a.n/4 + 255)/256), 1, 1 }, { 256, 1, 1 }, 0, [&]() { qwen4_prompt_add_parts<true>(p.parts, d.p, n_rows, log2_rows, n, n_rows); });
        for (size_t i = 0; i < a.n; ++i) bad += memcmp(&a.p[i], &d.p[i], 4) != 0;
    }
    printf("%3d rows, %4d tokens, k %4d, %3d SMs, %3d cuts in %2d tiles, %3d blocks: %s", n_rows, n, K, nsm, cuts, ntiles, blocks, bad || !rows || zero > a.n/100 ? "DIFFERENT" : "same bits");
    if (bad || !rows) printf(", %zu of %zu values, int8 rows %s", bad, a.n, rows ? "same" : "different");
    printf("\n");
    return bad == 0 && rows && zero <= a.n/100;
}

int main(int, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    return check(atoi(v[1]), atoi(v[2]), atoi(v[3]), atoi(v[4]), atoi(v[5])) ? 0 : 1;
}
