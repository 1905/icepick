// k_pick_top (pick.cu) against a sort: the best n tokens of random rows, with ties, few different values, -inf and NaN
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

char * emu_shared = (char *) aligned_alloc(16, 1024);

#include "pick.cu"
#include "exact.h"
#include <numeric>

static bool check(const char * name, int nrows, int ncols, int n_top, int kind, int seed) {
    std::mt19937 rng(seed);
    exact<float>   x((size_t) nrows*ncols);
    exact<int32_t> dst((size_t) nrows*2*n_top);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    for (size_t i = 0; i < x.n; ++i) x.p[i] = kind == 1 ? std::round(8.0f*dist(rng))/8.0f + 1e-3f*(rng() % 50) : dist(rng);
    for (int r = 0; r < nrows; ++r) {
        if (kind == 2) for (int k = 0; k < 30; ++k) x.p[(size_t) r*ncols + rng() % ncols] = 30.0f;
        if (kind == 3) for (int c = 0; c < ncols; ++c) if (rng() % 4) x.p[(size_t) r*ncols + c] = -INFINITY;
        if (kind == 4 && r % 2 == 0) x.p[(size_t) r*ncols + rng() % ncols] = NAN;
        if (kind == 5) std::fill(x.p + (size_t) r*ncols, x.p + (size_t) (r + 1)*ncols, 1.0f); // too many are equal: no list
    }
    std::fill(dst.p, dst.p + dst.n, -7);
    emu_launch({ (unsigned) nrows, 1, 1 }, { PICK_BLOCK_SIZE, 1, 1 }, 16, [&]() { k_pick_top(x.p, dst.p, ncols, ncols, n_top); });
    int bad = 0, lists = 0;
    for (int r = 0; r < nrows; ++r) {
        const float *   row = x.p + (size_t) r*ncols;
        const int32_t * got = dst.p + (size_t) r*2*n_top;
        const bool none = ncols < n_top || kind == 5 || (kind == 4 && r % 2 == 0);
        if (none) { bad += got[0] != -1; continue; }
        if (got[0] == -1 && kind != 0) { printf("no list for row %d\n", r); }
        lists++;
        std::vector<int> order(ncols); std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (int k = 0; k < n_top; ++k) bad += got[k] != order[k] || memcmp(&got[n_top + k], &row[order[k]], 4) != 0;
    }
    printf("%s: %d rows of %d, best %d: %s, %d lists\n", name, nrows, ncols, n_top, bad ? "DIFFERENT" : "same", lists);
    return bad == 0;
}

int main(int, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    switch (atoi(argv[1])) {
        case 0: return !(check("vocabulary of Muse", 3, 202048, 65, 0, 1) & check("few different values", 2, 202048, 65, 1, 2));
        case 1: return !(check("ties at the top", 3, 202048, 65, 2, 3) & check("three quarters -inf", 2, 65536, 65, 3, 4));
        case 2: return !(check("NaN", 4, 33000, 65, 4, 5) & check("all equal", 2, 33000, 65, 5, 6) & check("tail", 1, 33003, 65, 0, 7));
        case 3: return !(check("short rows", 3, 700, 65, 0, 8) & check("too short", 2, 64, 65, 0, 9) & check("1,027", 1, 1027, 65, 0, 10) & check("best 256", 2, 202048, 256, 0, 11));
    }
    return 1;
}
