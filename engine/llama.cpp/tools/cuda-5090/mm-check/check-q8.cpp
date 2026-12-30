// The Q8_0 ring kernel, the line kernel with the second job of mul_mat_q, and mul_mat_q with its second job on random matrices: every bit of the result must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif


alignas(16) char data_mmq_ring[2*(128 + 128)*144];
alignas(16) int  data_mul_mat_q[32*1024];
alignas(16) int  ids_dst_shared[1024];
char * emu_shared = data_mmq_ring;

#include "mmq.cuh"
#include "mmq-ring-kernel.cuh"
#include "mmq-flow-kernel.cuh"
#include "exact.h"
#include "old-way.h"

static bool check(int nrows, int ncols, int K, int nsm, int variant, std::mt19937 & rng) {
    const int nb = K/32, stride = nb;
    const int ntj = (ncols + 127)/128, nti = (nrows + 127)/128, ntiles = nti*ntj, niters = K/256;

    exact<block_q8_0>     x((size_t) nrows*nb);
    // the kernels read whole tiles. The room behind the rows is what ggml_cuda_mul_mat_q gives them. OLD_ROOM: what it gave to mid-rows before the
    // repair, then the old way is fine and the new kernels read behind the end
    const int width = ncols <= 128 ? best_width(ncols, nrows % 128 != 0) : 128;
    exact<block_q8_1_mmq> y((size_t) ncols*(K/128) + (ncols > 128 || getenv("OLD_ROOM") ? room_of_old_way(width) : 128 + 8));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.n; ++i) {
        x.p[i].d = __float2half(dist(rng)*0.01f);
        for (int k = 0; k < 32; ++k) x.p[i].qs[k] = (int8_t) (rng() % 255 - 127);
    }
    for (size_t i = 0; i < y.n; ++i) {
        for (int k = 0; k < 4; ++k) y.p[i].d4[k] = std::fabs(dist(rng))*0.02f;
        for (int k = 0; k < 128; ++k) y.p[i].qs[k] = (int8_t) (rng() % 255 - 127);
    }
    exact<float> a((size_t) nrows*ncols), b((size_t) nrows*ncols);
    std::fill(a.p, a.p + a.n, -1.0f); std::fill(b.p, b.p + b.n, -2.0f);

    old_way(x.p, y.p, a.p, nrows, ncols, K, nsm, width);
    if (getenv("OLD_ROOM")) printf("the old way with tiles of %d columns and %d columns of room: fine\n", width, room_of_old_way(width));
    // of the line kernel
    const int nwaves = (ntiles + nsm - 1)/nsm, eff = 100*ntiles/(nsm*nwaves), nblocks = eff >= 90 ? ntiles : std::min(nsm, ntiles*niters);
    const uint3 one = init_fastdiv_values(1);
    const bool fb = nrows % 128 != 0;

    mmq_ring_params p = {};
    p.x = (const char *) x.p; p.y = (const char *) y.p; p.dst = b.p; p.nrows_x = nrows; p.ncols = ncols; p.nstages = K/128; p.stride_col_dst = nrows; p.row_bytes = nb*sizeof(block_q8_0);
    if (!mmq_ring_get_split(p.split, nrows, ncols, K, nsm)) { printf("no split\n"); return false; }
    const int I = variant == 0 || variant == 4 ? 128 : variant == 1 || variant == 5 ? 64 : 32, J = variant == 0 || variant == 4 ? 128 : 64;
    p.nti = (nrows + I - 1)/I; p.ntj = (ncols + J - 1)/J;
    emu_shared = data_mmq_ring;
    emu_launch({ (unsigned) std::min(p.nti*p.ntj, nsm), 1, 1 }, { 32, 8, 1 }, MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(I, J), [&]() {
        variant == 0 ? (p.split.any ? mul_mat_q8_0_ring<128, 128, 2, 2, true>(p) : mul_mat_q8_0_ring<128, 128, 2, 2, false>(p)) :
        variant == 1 ? mul_mat_q8_0_ring<64, 64, 1, 2, true>(p) : variant >= 3 ? (void) 0 : mul_mat_q8_0_ring<32, 64, 1, 4, true>(p);
    });

    if (variant >= 4) { // q8-flow: tiles of 128, tiles of 64
        if (nrows % 128 != 0) { return true; }
        const int F = variant == 5 ? 64 : 128;
        std::fill(b.p, b.p + b.n, -2.0f);
        p.nti = nrows/F; p.ntj = (ncols + F - 1)/F;
        const bool split = p.split.any;
        emu_launch({ (unsigned) std::min(p.nti*p.ntj, nsm), 1, 1 }, { 32, 8, 1 }, MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(F, F), [&]() {
            variant == 4 ? (split ? mul_mat_q8_0_flow<128, 128,  8, 2, true>(p) : mul_mat_q8_0_flow<128, 128,  8, 2, false>(p)) :
                           (split ? mul_mat_q8_0_flow< 64,  64,  8, 2, true>(p) : mul_mat_q8_0_flow< 64,  64,  8, 2, false>(p));
        });
        if (ncols <= 80 && variant == 4) { // mid-rows: the tile of 80 columns in its place
            std::fill(b.p, b.p + b.n, -2.0f);
            emu_launch({ (unsigned) std::min(p.nti, nsm), 1, 1 }, { 32, 8, 1 }, MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(128, 80), [&]() {
                split ? mul_mat_q8_0_flow<128, 80, 8, 2, true>(p) : mul_mat_q8_0_flow<128, 80, 8, 2, false>(p);
            });
        }
    }
    if (variant == 3) {
        mmq_line_params q = {};
        exact<float> tmp2((size_t) nblocks*128*128);
        std::fill(b.p, b.p + b.n, -2.0f);
        q.x = p.x; q.y = p.y; q.dst = b.p; q.tmp = tmp2.p; q.nrows_x = nrows; q.ncols = ncols; q.nstages = K/128; q.stride_col_dst = nrows; q.row_bytes = p.row_bytes; q.nti = nti; q.ntj = ntj; q.nblocks = nblocks;
        emu_launch({ (unsigned) (nblocks == ntiles ? std::min(ntiles, nsm) : nblocks), 1, 1 }, { 32, MMQ_LINE_NTHREADS/32, 1 }, MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(128, 128), [&]() { mul_mat_q8_0_line(q); });
        if (ntiles % nblocks != 0) {
            emu_shared = (char *) data_mul_mat_q;
            emu_launch({ (unsigned) nblocks, 4, 1 }, { 32, 4, 1 }, 64, [&]() {
                (fb ? mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, 128, true, GGML_PREC_Q8, GGML_TYPE_F32> : mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, 128, false, GGML_PREC_Q8, GGML_TYPE_F32>)(
                    nullptr, nullptr, b.p, tmp2.p, init_fastdiv_values(nb), nrows, ncols, nrows, one, 0, one, 0, init_fastdiv_values(ntj), make_uint3(0, 0, 0));
            });
        }
    }

    size_t bad = 0, first = 0;
    for (size_t i = 0; i < a.n; ++i) if (memcmp(&a.p[i], &b.p[i], 4) != 0 && bad++ == 0) first = i;
    int nsplit = 0; for (int t = 0; p.split.any && t < ntiles; ++t) nsplit += __builtin_popcount(p.split.mask[t]);
    printf("%5d rows x %4d columns, k %4d, %3d SMs, %s %3d x %3d, %3d cuts in %3d tiles: %s", nrows, ncols, K, nsm, variant == 3 ? "line" : variant >= 4 ? "flow" : "tile", variant == 3 ? 128 : I, variant == 3 ? 128 : J, nsplit, ntiles, bad ? "DIFFERENT" : "same bits");
    if (bad) printf(", %zu of %zu values, first at row %zu column %zu: %.9g %.9g", bad, a.n, first % nrows, first / nrows, a.p[first], b.p[first]);
    printf("\n");
    return bad == 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    std::mt19937 rng(argc > 5 ? atoi(argv[5]) : 1);
    if (argc > 5) { // rows columns k SMs seed [first kernel, last kernel]
        bool ok = true;
        for (int v = argc > 6 ? atoi(argv[6]) : 0; v <= (argc > 7 ? atoi(argv[7]) : 5); ++v) ok &= check(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), v, rng);
        return ok ? 0 : 1;
    }
    return 1;
}
