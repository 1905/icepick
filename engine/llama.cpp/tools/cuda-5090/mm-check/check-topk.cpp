// top_k_rows_one against the ten jobs of top_k_radix_cuda in plain C++: the same columns in every row, with many equal values,
// infinities and both zeros.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

alignas(16) int data_top_k_one[25*1024];
char * emu_shared = (char *) data_top_k_one;

#include "top-k-rows-kernel.cuh"
#include "exact.h"

static bool check(int ncols, int nrows, int k, int kind, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    exact<float> x((size_t) ncols*nrows);
    for (size_t i = 0; i < x.n; ++i) {
        const float v = dist(rng);
        x.p[i] = kind == 0 ? v : kind == 1 ? std::max(0.0f, v) : kind == 2 ? (float) (int) (4*v) : rng() % 3 ? -INFINITY : v;
        if (kind > 0 && rng() % 50 == 0) x.p[i] = -0.0f;
    }
    exact<int> d((size_t) k*nrows);
    std::fill(d.p, d.p + d.n, -1);
    emu_launch({ (unsigned) nrows, 1, 1 }, { TOP_K_ONE_NTHREADS, 1, 1 }, top_k_one_nbytes_shared(ncols), [&]() { top_k_rows_one(x.p, d.p, ncols, k); });
    int bad = 0;
    for (int r = 0; r < nrows; ++r) {
        std::vector<int> want(ncols), got(d.p + (size_t) r*k, d.p + (size_t) (r + 1)*k);
        for (int i = 0; i < ncols; ++i) want[i] = i;
        const float * v = x.p + (size_t) r*ncols;
        std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return top_k_float_to_ordered(v[a]) > top_k_float_to_ordered(v[b]); });
        want.resize(k);
        std::sort(want.begin(), want.end()); std::sort(got.begin(), got.end());
        bad += want != got;
    }
    printf("%5d columns, %3d rows, the %4d largest, kind %d: %s\n", ncols, nrows, k, kind, bad ? "DIFFERENT" : "same columns");
    return bad == 0;
}

// the lists of a group and their masks, against plain loops
static bool check_lists(int n_rows, int n_group, int n_pick, int n_top, int n_extra, int n_pad, int seed) {
    std::mt19937 rng(seed);
    const int groups = (n_rows + n_group - 1)/n_group, n_kv = 4*n_pick - 6, n_res = std::min(n_pick, n_group*n_top)*4 + n_group*n_extra + n_pad;
    exact<int32_t> top((size_t) n_top*n_rows), blocks((size_t) 4*n_pick), extra((size_t) n_extra*n_rows), list((size_t) n_res*groups);
    exact<float>   score((size_t) n_pick*n_rows);
    exact<half>    mask((size_t) n_res*groups*n_group);
    for (int i = 0; i < 4*n_pick; ++i) blocks.p[i] = rng() % 40 ? i : -1; // the last cells are behind n_kv
    for (size_t i = 0; i < score.n; ++i) score.p[i] = rng() % 10 ? (float) (rng() % 100) : -INFINITY;
    for (size_t i = 0; i < extra.n; ++i) extra.p[i] = rng() % 5 ? (int) (rng() % n_kv) : -1;
    std::vector<int> perm(n_pick);
    for (int r = 0; r < n_rows; ++r) {
        for (int i = 0; i < n_pick; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < n_top; ++i) top.p[(size_t) r*n_top + i] = rng() % 60 ? perm[i] : -1;
    }
    memset(list.p, 0x55, list.n*4); memset(mask.p, 0x55, mask.n*2);
    top_k_lists_params p = {};
    p.top_k = top.p; p.score = score.p; p.blocks = blocks.p; p.extra = extra.p; p.list = list.p; p.mask = mask.p;
    p.n_res = n_res; p.n_rows = n_rows; p.n_kv = n_kv; p.n_group = n_group; p.n_top = n_top; p.n_pick = n_pick; p.n_extra = n_extra;
    p.s_top_k = n_top; p.s_score = n_pick; p.s_extra = n_extra; p.s_list = n_res; p.s_mask = n_res;
    emu_launch({ (unsigned) groups, 1, 1 }, { TOP_K_ONE_NTHREADS, 1, 1 }, top_k_lists_nbytes_shared(n_pick), [&]() { top_k_rows_lists(p); });

    size_t bad = 0, cells = 0;
    for (int g = 0; g < groups; ++g) {
        int e = 0;
        const auto emit = [&](int c, unsigned rows) {
            c = c >= 0 && c < n_kv ? c : -1;
            bad += list.p[(size_t) g*n_res + e] != c; cells += c >= 0;
            for (int j = 0; j < n_group; ++j) {
                const half h = __float2half(c >= 0 && (rows >> j & 1) ? 0.0f : -INFINITY);
                bad += memcmp(&mask.p[((size_t) g*n_group + j)*n_res + e], &h, 2) != 0;
            }
            ++e;
        };
        std::vector<unsigned> rows_of(n_pick, 0);
        for (int j = 0; j < n_group && g*n_group + j < n_rows; ++j) for (int i = 0; i < n_top; ++i) {
            const int r = g*n_group + j, t = top.p[(size_t) r*n_top + i];
            if (t >= 0 && score.p[(size_t) r*n_pick + t] > -INFINITY) rows_of[t] |= 1u << j;
        }
        for (int i = 0; i < n_pick; ++i) if (rows_of[i]) for (int b = 0; b < 4; ++b) emit(blocks.p[4*i + b], rows_of[i]);
        for (int j = 0; j < n_group; ++j) for (int i = 0; i < n_extra; ++i) emit(g*n_group + j < n_rows ? extra.p[(size_t) (g*n_group + j)*n_extra + i] : -1, 1u << j);
        while (e < n_res) emit(-1, 0);
    }
    printf("%3d rows in groups of %d, %4d of %4d picks, %3d extra cells: %s (%zu cells)\n", n_rows, n_group, n_top, n_pick, n_extra, bad ? "DIFFERENT" : "same lists and masks", cells);
    return bad == 0 && cells > 0;
}

int main(int c, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (c == 8) return check_lists(atoi(v[1]), atoi(v[2]), atoi(v[3]), atoi(v[4]), atoi(v[5]), atoi(v[6]), atoi(v[7])) ? 0 : 1;
    return check(atoi(v[1]), atoi(v[2]), atoi(v[3]), atoi(v[4]), atoi(v[5])) ? 0 : 1;
}
