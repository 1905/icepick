// mid-rows: for every number of rows and the matrices of the model, the kernels of a prompt block must cut k at the same places as mul_mat_q does
// in every column, else they add up in another order. Only the numbers, no kernel runs. From 256 rows on nothing changed since 0.1.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif
#include <map>
#include <set>

alignas(16) int data_mul_mat_q[16];
alignas(16) int ids_dst_shared[16];
char * emu_shared = (char *) data_mul_mat_q;

#include "mmq.cuh"
#include "mmq-ring-split.h"
#include "exact.h"
#include "old-way.h"
#include "fusion.cuh"

// tile of 128 rows and column of a value -> the steps of k at which a block of mul_mat_q starts, as in launch_mul_mat_q_impl and mul_mat_q
static std::map<std::pair<int, int>, uint32_t> cuts_of_mul_mat_q(const int rows, const int n, const int k, const int nsm, const int J) {
    const int nti = (rows + 127)/128, ntj = (n + J - 1)/J, ntiles = nti*ntj, steps = k/256;
    const int64_t blocks = 100*ntiles/(nsm*((ntiles + nsm - 1)/nsm)) >= 90 ? ntiles : std::min(nsm, ntiles*steps);
    std::map<std::pair<int, int>, uint32_t> res;
    for (int64_t b = 0; b < blocks; ++b) {
        int64_t kbc = b*(int64_t(ntiles)*8*steps)/blocks;
        kbc -= kbc % (8*steps) % 8;
        const int t = kbc/(8*steps), s = kbc % (8*steps)/8;
        for (int col = t % ntj*J; s > 0 && col < std::min(n, (t % ntj + 1)*J); ++col) res[{ t/ntj, col }] |= 1u << s;
    }
    return res;
}

int main() {
    int n_same = 0, n_old = 0, n_bad = 0;
    for (const auto & [k, rows] : { std::pair<int, int> { 2048, 12288 }, { 256, 8192 }, { 8192, 260 }, { 4096, 2048 }, { 2048, 8192 }, { 2048, 512 }, { 512, 2048 }, { 2048, 64 } }) {
        for (int n = 1; n < 256; ++n) {
            if (!ggml_cuda_is_prompt_block(n)) { ++n_old; continue; }
            const auto old = cuts_of_mul_mat_q(rows, n, k, 170, best_width(n, rows % 128 != 0));
            mmq_ring_split split;
            bool ok = mmq_ring_get_split(split, rows, n, k, 170);
            for (int ti = 0; ti < (rows + 127)/128 && ok; ++ti) for (int col = 0; col < n && ok; ++col) {
                const auto it = old.find({ ti, col });
                ok = (it == old.end() ? 0 : it->second) == (split.any ? split.mask[ti*split.ntj + col/128] : 0);
            }
            if (!ok && n_bad++ < 5) printf("%d x %d with %d rows: OTHER CUTS, mul_mat_q has tiles of %d columns\n", k, rows, n, best_width(n, rows % 128 != 0));
            n_same += ok;
        }
    }
    printf("mid-rows: %d products cut as mul_mat_q does, %d stay on mul_mat_q, %d differ\n", n_same, n_old, n_bad);
    for (const auto & [n, on] : { std::pair<int, bool> { 24, false }, { 25, true }, { 128, true }, { 129, false }, { 255, false }, { 256, true } }) {
        if (ggml_cuda_is_prompt_block(n) != on) { printf("%d rows: %s\n", n, on ? "should run the new kernels" : "should run the old kernels"); ++n_bad; }
    }
    return n_bad == 0 ? 0 : 1;
}
