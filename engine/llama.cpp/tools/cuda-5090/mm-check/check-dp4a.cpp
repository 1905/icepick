// dp4a-t16 (mmq-dp4a-kernel.cuh) on random Q4_K matrices against the sum of the exact products in double precision, for one matrix and for several in one job.
// All buffers have their exact size, so the address sanitizer sees a read behind the last row, column or unit. Columns that are not there must not be written.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

alignas(16) static char shared_none[1024];
char * emu_shared = shared_none;

#include "muse.cuh"
#include "vecdotq.cuh"
#undef  __shared__
#define __shared__ static // an array of a fixed size: one for all threads
#include "mmq-dp4a-kernel.cuh"
#include "exact.h"

template <int NT, bool narrow>
static bool check(const std::vector<int> & rows, const int nunits, const int ncols, const int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const int stride = nunits*8 + (seed % 2)*8; // rows of src1 can have padding
    exact<block_q8_1> y((size_t) (ncols - 1)*stride + nunits*8);
    for (size_t i = 0; i < y.n; ++i) {
        const float d = dist(rng)*0.02f;
        int sum = 0;
        for (int k = 0; k < 32; ++k) sum += y.p[i].qs[k] = (int8_t) (rng() % 255 - 127);
        y.p[i].ds = make_half2(d, d*sum);
    }
    std::vector<exact<block_q4_K> *> w;
    std::vector<exact<float> *>      dst;
    ggml_cuda_products p = {};
    int nblocks = 0;
    for (int k = 0; k < MUSE_MAX_PRODUCTS; ++k) {
        if (k < (int) rows.size()) {
            w.push_back(new exact<block_q4_K>((size_t) rows[k]*nunits));
            for (size_t i = 0; i < w[k]->n; ++i) {
                for (size_t b = 0; b < sizeof(block_q4_K); ++b) ((uint8_t *) &w[k]->p[i])[b] = rng();
                w[k]->p[i].dm = make_half2(dist(rng)*0.01f, dist(rng)*0.01f);
            }
            dst.push_back(new exact<float>((size_t) rows[k]*ncols));
            std::fill(dst[k]->p, dst[k]->p + dst[k]->n, -12345.0f);
            p.x[k] = (const char *) w[k]->p; p.dst[k] = dst[k]->p; p.nrows[k] = rows[k]; p.stride_col_dst[k] = rows[k];
            nblocks += (rows[k] + dp4a_rows_per_block(narrow) - 1)/dp4a_rows_per_block(narrow);
        }
        p.end[k] = nblocks;
    }
    emu_launch({ (unsigned) nblocks, 1, 1 }, { 32, DP4A_NTHREADS/32, 1 }, sizeof(shared_none), [&]() { mul_mat_q4_K_dp4a<NT, narrow>(p, y.p, nunits, ncols, stride); });

    double err = 0.0, all = 0.0, worst = 0.0;
    size_t unset = 0;
    for (size_t m = 0; m < rows.size(); ++m) for (int c = 0; c < ncols; ++c) for (int r = 0; r < rows[m]; ++r) {
        double ref = 0.0;
        for (int u = 0; u < nunits; ++u) {
            const block_q4_K & b = w[m]->p[(size_t) r*nunits + u];
            // the 6 bit scales and mins as the CPU reads them, see ggml_vec_dot_q4_K_q8_K_generic
            uint32_t ut[4]; memcpy(ut, b.scales, 12);
            ut[3] = ((ut[2] >> 4) & 0x0f0f0f0fu) | (((ut[1] >> 6) & 0x03030303u) << 4);
            const uint32_t ux = ut[1] & 0x3f3f3f3fu;
            ut[1] = (ut[2] & 0x0f0f0f0fu) | (((ut[0] >> 6) & 0x03030303u) << 4);
            ut[2] = ux; ut[0] &= 0x3f3f3f3fu;
            const uint8_t * sc = (const uint8_t *) &ut[0], * mn = (const uint8_t *) &ut[2];
            for (int s = 0; s < 8; ++s) {
                const block_q8_1 & q = y.p[(size_t) c*stride + 8*u + s];
                int dot = 0;
                for (int k = 0; k < 32; ++k) dot += ((b.qs[32*(s/2) + k] >> 4*(s%2)) & 15)*q.qs[k];
                ref += (double) __half2float(b.dm.x)*sc[s]*__half2float(q.ds.x)*dot - (double) __half2float(b.dm.y)*mn[s]*__half2float(q.ds.y);
            }
        }
        const float v = dst[m]->p[(size_t) c*rows[m] + r];
        unset += v == -12345.0f;
        err += (v - ref)*(v - ref); all += ref*ref; worst = std::max(worst, fabs(v - ref));
    }
    const double nmse = err/all;
    const bool ok = unset == 0 && nmse < 1e-11;
    printf("%2d columns in tiles of %2d, %s, %2d units, rows", ncols, NT, narrow ? "4 rows a block " : "16 rows a block", nunits);
    for (int r : rows) printf(" %d", r);
    printf(": nmse %.2g, worst %.2g%s: %s\n", nmse, worst, unset ? ", NOT ALL WRITTEN" : "", ok ? "ok" : "FAILED");
    for (auto * e : w) delete e;
    for (auto * e : dst) delete e;
    return ok;
}

template <int NT> static bool both(const std::vector<int> & rows, int nunits, int ncols, int seed) {
    return check<NT, false>(rows, nunits, ncols, seed) & check<NT, true>(rows, nunits, ncols, seed);
}

int main(int, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true;
    switch (atoi(argv[1])) {
        case 0: ok = both<4>({ 16 }, 1, 2, 1) & both<4>({ 17 }, 2, 3, 2) & both<4>({ 33 }, 3, 4, 3); break; // rows that do not fill the last block
        case 1: ok = both<8>({ 1 }, 5, 5, 4) & both<8>({ 47 }, 2, 6, 5) & both<8>({ 32 }, 7, 7, 6) & both<8>({ 19 }, 4, 8, 7); break;
        case 2: ok = both<16>({ 16 }, 3, 9, 8) & both<16>({ 21 }, 2, 12, 9) & both<16>({ 40 }, 5, 15, 10) & both<16>({ 64 }, 26, 16, 11); break;
        case 3: ok = both<4>({ 40, 5, 16 }, 3, 4, 12) & both<8>({ 32, 16, 16, 31 }, 2, 8, 13) & both<16>({ 18, 2 }, 4, 16, 14); break; // several matrices in one job
        case 4: ok = both<16>({ 20 }, 78, 13, 15) & both<8>({ 36, 4, 4 }, 26, 5, 16); break; // the row lengths of Muse Glimmer: 19,968 and 6,656 values
    }
    return ok ? 0 : 1;
}
