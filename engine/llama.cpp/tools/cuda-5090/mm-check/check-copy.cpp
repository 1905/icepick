// copy-rows (mmq-copy-kernel.cuh) and mul_mat_q with its second job on random Q4_K matrices: every bit of the result must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

alignas(16) char data_mmq_copy[256*1024];
alignas(16) int  data_mul_mat_q[32*1024];
alignas(16) int  ids_dst_shared[1024];
char * emu_shared = (char *) data_mul_mat_q;

static float __fadd_rn(float a, float b) { return a + b; }

#include "mmq.cuh"
#include "mmq-copy-kernel.cuh"
#include "exact.h"

using block_x = block_q4_K;
static const uint3 one = init_fastdiv_values(1);

template <int J, bool fallback, bool gate>
static void old_way(const exact<block_x> & x, const exact<block_x> & xg, const exact<block_q8_1_mmq> & y, float * dst, int nrows, int ncols, int nunits, int nb) {
    const int I = gate ? 64 : 128, nti = (nrows + I - 1)/I;
    emu_shared = (char *) data_mul_mat_q;
    exact<float> tmp(nb > 0 ? (size_t) nb*J*128 : 1);
    emu_launch(gate ? emu_idx { 1, (unsigned) nti, 1 } : emu_idx { (unsigned) (nb > 0 ? nb : nti), 1, 1 }, { 32, 8, 1 }, sizeof(data_mul_mat_q), [&]() {
        mul_mat_q<GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8, gate>((const char *) x.p, (const char *) xg.p, (const int *) y.p, nullptr, nullptr, dst, tmp.p, nullptr, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            init_fastdiv_values(nunits), nrows, ncols, nunits, ncols, nrows, one, one, 0, 0, 0, one, one, 0, 0, 0, one, make_uint3(0, 0, 0), GGML_TYPE_F32);
    });
    if (nb > 0) {
        emu_launch({ (unsigned) nb, 4, 1 }, { 32, 4, 1 }, 64, [&]() {
            mul_mat_q_stream_k_fixup<GGML_TYPE_Q4_K, J, fallback, GGML_PREC_Q8, GGML_TYPE_F32>(nullptr, nullptr, dst, tmp.p, init_fastdiv_values(nunits), nrows, ncols, nrows, one, 0, one, 0, one, make_uint3(0, 0, 0));
        });
    }
}

template <int NCG, bool one, int NW, mmq_copy_mode mode, bool gate>
static bool check(const char * name, int nrows, int ncols, int nunits, int nsm, int seed) {
    std::mt19937 rng(seed);
    const int ncg = (ncols + 7)/8, J = ncols <= 24 ? 24 : ncols <= 32 ? 32 : ncols <= 40 ? 40 : ncols <= 48 ? 48 : ncols <= 64 ? 64 : 80;
    exact<block_x> x((size_t) nrows*nunits), xg(gate ? x.n : 1);
    exact<block_q8_1_mmq> y((size_t) ncols*nunits*2 + 128 + 8);
    exact<int4> yf((size_t) nunits*ncg*MMQ_FEW_Q8_1_INT4);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (const exact<block_x> * w : { &x, &xg }) for (size_t i = 0; i < w->n; ++i) {
        for (size_t k = 0; k < sizeof(block_x); ++k) ((uint8_t *) &w->p[i])[k] = rng();
        w->p[i].dm = make_half2(dist(rng)*0.01f, dist(rng)*0.01f);
    }
    for (size_t i = 0; i < yf.n; ++i) for (int k = 0; k < 16; ++k) ((uint8_t *) &yf.p[i])[k] = 0xFF; // NaN behind the last column, nobody may write it
    for (int u = 0; u < nunits; ++u) for (int c = 0; c < ncols; ++c) for (int s = 0; s < 8; ++s) {
        block_q8_1_mmq & b = y.p[(size_t) (2*u + s/4)*ncols + c];
        const half2 ds = make_half2(dist(rng)*0.02f, dist(rng) - 0.5f);
        b.ds4[s%4] = ds;
        int4 * yg = yf.p + (size_t) (u*ncg + c/8)*MMQ_FEW_Q8_1_INT4; // as quantize_mmq_few_store
        const int g = c%8;
        ((half2 *) (yg + 4*32 + 4*(g/2) + s/2))[2*(s%2) + g%2] = ds;
        for (int k = 0; k < 32; k += 4) {
            int8_t q[4];
            for (int l = 0; l < 4; ++l) b.qs[32*(s%4) + k + l] = q[l] = (int8_t) (rng() % 255 - 127);
            memcpy((int *) (yg + (s/2)*32 + 4*g + (k%16)/4) + 2*(s%2) + k/16, q, 4);
        }
    }
    // as in launch_mul_mat_q_impl
    const int ntiles = (nrows + 127)/128, nwaves = (ntiles + nsm - 1)/nsm, eff = 100*ntiles/(nsm*nwaves);
    int nb = gate || eff >= 90 ? ntiles : std::min(nsm, ntiles*nunits);
    nb = nb == ntiles ? 0 : nb;
    if ((mode == MMQ_COPY_PLAIN && nb > 0) || (mode == MMQ_COPY_CUT && nb == 0)) { printf("%s: this kernel does not take %d rows on %d SMs\n", name, nrows, nsm); return false; }

    exact<float> a((size_t) nrows*ncols), b(a.n);
    std::fill(a.p, a.p + a.n, -1.0f); std::fill(b.p, b.p + b.n, -2.0f);
    const auto old = [&](auto fb) {
        constexpr bool f = decltype(fb)::value;
        if constexpr (f) { nrows ? old_way<128, true, gate && !f>(x, xg, y, a.p, nrows, ncols, nunits, nb) : (void) 0; }
        else switch (J) {
            case 24: old_way<24, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
            case 32: old_way<32, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
            case 40: old_way<40, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
            case 48: old_way<48, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
            case 64: old_way<64, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
            default: old_way<80, false, gate>(x, xg, y, a.p, nrows, ncols, nunits, nb); break;
        }
    };
    nrows % 128 != 0 && !gate ? old(std::true_type{}) : old(std::false_type{});

    exact<float> tmp(mode == MMQ_COPY_CUT ? (size_t) nb*ncols*128 : 1);
    mmq_copy_params p = {};
    p.p.x[0] = (const char *) x.p; p.p.x[1] = (const char *) xg.p; p.p.dst[0] = b.p; p.p.nrows[0] = nrows; p.p.stride_col_dst[0] = nrows;
    const int I_dst = NW*(gate ? 8 : 16), nblocks = mode == MMQ_COPY_CUT ? nb : (nrows + I_dst - 1)/I_dst;
    for (int & e : p.p.end) e = nblocks;
    p.y = yf.p; p.tmp = tmp.p; p.row_bytes = (int64_t) nunits*sizeof(block_x); p.nunits = nunits; p.ncols = ncols; p.ncg = ncg; p.nb[0] = nb;
    emu_shared = data_mmq_copy;
    emu_launch({ (unsigned) nblocks, 1, 1 }, { 32, NW, 1 }, MMQ_COPY_NSTAGES*mmq_copy_nbytes_stage(NW, NCG), [&]() { mul_mat_q4_K_copy<NCG, one, NW, mode, gate>(p); });
    if (mode == MMQ_COPY_CUT) {
        emu_launch({ (unsigned) ntiles, (unsigned) (ncols + MMQ_COPY_ADD_COLS - 1)/MMQ_COPY_ADD_COLS, 1 }, { 128, 1, 1 }, 64, [&]() { mmq_copy_add_parts(b.p, tmp.p, nrows, ncols, nrows, nunits, nb); });
    }
    size_t bad = 0, first = 0, unset = 0;
    for (size_t i = 0; i < a.n; ++i) { if (memcmp(&a.p[i], &b.p[i], 4) != 0 && bad++ == 0) first = i; unset += a.p[i] == -1.0f || !(a.p[i] == a.p[i]); }
    printf("%s: %5d rows x %2d columns, %3d units, %3d SMs, %3d blocks of the old way, %d groups%s, %d warps: %s", name, nrows, ncols, nunits, nsm, nb, NCG, one ? " (the last with one column)" : "", NW, bad ? "DIFFERENT" : unset ? "NOT ALL WRITTEN" : "same bits");
    if (bad) printf(", %zu of %zu values, first at row %zu column %zu: %.9g %.9g", bad, a.n, first % nrows, first / nrows, a.p[first], b.p[first]);
    printf("\n");
    return bad + unset == 0;
}

int main(int, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true;
    switch (atoi(argv[1])) {
        case 0: ok = check<9, true, 8, MMQ_COPY_PLAIN, true >("gate and up", 128, 65, 3, 170, 1) & check<9, true, 4, MMQ_COPY_PLAIN, true >("gate and up", 128, 65, 2, 170, 2); break;
        case 1: ok = check<9, true, 8, MMQ_COPY_PLAIN, false>("no cuts",  256, 65, 3, 2, 3) & check<9, false, 4, MMQ_COPY_PLAIN, false>("no cuts", 256, 72, 4, 1, 4); break;
        case 2: ok = check<9, true, 8, MMQ_COPY_PLAIN, false>("no cuts, last tile not full", 192, 65, 2, 2, 5) & check<8, false, 8, MMQ_COPY_PLAIN, true>("gate and up", 64*2, 64, 2, 170, 6); break;
        case 3: ok = check<9, true, 4, MMQ_COPY_WHOLE, false>("whole", 256, 65, 9, 7, 7) & check<9, true, 4, MMQ_COPY_WHOLE, false>("whole", 128, 65, 7, 5, 8); break;
        case 4: ok = check<9, true, 4, MMQ_COPY_WHOLE, false>("whole, a cut at each unit", 128, 65, 6, 170, 9) & check<9, true, 2, MMQ_COPY_WHOLE, false>("whole", 256, 65, 6, 7, 10); break;
        case 5: ok = check<9, true, 8, MMQ_COPY_CUT, false>("cut", 256, 65, 13, 7, 11) & check<9, false, 8, MMQ_COPY_CUT, false>("cut", 256, 66, 10, 5, 12); break;
        case 6: ok = check<9, true, 8, MMQ_COPY_CUT, false>("cut", 384, 65, 7, 11, 13); break;
        case 7: ok = check<5, false, 4, MMQ_COPY_WHOLE, false>("whole, fewer groups", 128, 25, 6, 4, 14) & check<5, false, 8, MMQ_COPY_CUT, false>("cut, fewer groups", 256, 33, 5, 3, 15) & check<7, false, 8, MMQ_COPY_PLAIN, true>("gate and up, fewer groups", 64*2, 48, 3, 170, 16); break;
        case 8: ok = check<8, false, 8, MMQ_COPY_CUT, false>("cut", 256, 64, 9, 7, 17) & check<8, false, 4, MMQ_COPY_WHOLE, false>("whole", 256, 64, 9, 7, 18) & check<7, false, 4, MMQ_COPY_WHOLE, false>("whole", 256, 56, 5, 7, 19); break;
        case 9: ok = check<9, true, 4, MMQ_COPY_WHOLE, false>("whole, last tile not full", 192, 65, 5, 7, 20) & check<9, true, 8, MMQ_COPY_CUT, false>("cut, last tile not full", 320, 65, 7, 8, 21); break;
        // the cuts on cards with fewer SMs: RTX 3090 (82), A5000 (64), A6000 (84), RTX 4000 Ada (48), RTX 4090 (128)
        case 10: ok = check<9, true, 8, MMQ_COPY_CUT, false>("cut, RTX 3090", 2048, 65, 10, 82, 22); break;
        case 11: ok = check<9, true, 4, MMQ_COPY_WHOLE, false>("whole, RTX 3090", 1280, 65, 10, 82, 23) & check<9, true, 4, MMQ_COPY_WHOLE, false>("whole, RTX 4000 Ada", 640, 65, 12, 48, 24); break;
        case 12: ok = check<9, true, 8, MMQ_COPY_CUT, false>("cut, A5000", 1664, 65, 8, 64, 25) & check<9, false, 8, MMQ_COPY_CUT, false>("cut, A6000", 2176, 70, 6, 84, 26); break;
        case 13: ok = check<9, true, 8, MMQ_COPY_CUT, false>("cut, RTX 4090", 3328, 65, 6, 128, 27); break;
    }
    return ok ? 0 : 1;
}
