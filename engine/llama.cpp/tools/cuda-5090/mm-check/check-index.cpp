// lightning_indexer_kernel_tile and lightning_indexer_kernel_wide on random keys and questions: the same scores.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

#include "lightning-indexer.cu"
#include "exact.h"

static bool check(int n_kv, int n_batch, int n_stream, bool weights, int seed) {
    constexpr int D = 128, H = 4;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    exact<float> q((size_t) D*H*n_batch*n_stream), k((size_t) D*n_kv*n_stream), w((size_t) H*n_batch*n_stream);
    exact<half>  m((size_t) n_kv*n_batch);
    exact<float> d1((size_t) n_kv*n_batch*n_stream), d2(d1.n);
    for (size_t i = 0; i < q.n; ++i) q.p[i] = dist(rng);
    for (size_t i = 0; i < k.n; ++i) k.p[i] = dist(rng)*std::exp2(float((int) (rng() % 9) - 4));
    for (size_t i = 0; i < w.n; ++i) w.p[i] = dist(rng);
    for (size_t i = 0; i < m.n; ++i) m.p[i] = __float2half(rng() % 4 ? 0.0f : -INFINITY);
    std::fill(d1.p, d1.p + d1.n, -7.0f); std::fill(d2.p, d2.p + d2.n, -7.0f);

    const size_t nb1 = n_kv*4, nb2 = nb1*n_batch, nb3 = nb2, nbq1 = D*4, nbq2 = nbq1*H, nbq3 = nbq2*n_batch, nbk = D*4, nbk3 = nbk*n_kv, nbw1 = H*4, nbw3 = nbw1*n_batch, nbm1 = n_kv*2, nbm3 = nbm1*n_batch;
    const float * W = weights ? w.p : nullptr;
    const float fill = 1.0f/std::sqrt((float) D);
    emu_launch({ (unsigned) (n_kv + 63)/64, (unsigned) (n_batch + 7)/8, (unsigned) n_stream }, { 32, 8, 1 }, 0, [&]() {
        lightning_indexer_kernel_tile<8, 64, D, H, GGML_TYPE_F32>(q.p, (const char *) k.p, W, m.p, d1.p, n_stream, n_batch, n_kv, nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk, nbk, nbk3, nbw1, nbw3, nbw3, nbm1, nbm3, nbm3, 1, fill);
    });
    emu_launch({ (unsigned) (n_kv + 255)/256, (unsigned) (n_batch + 7)/8, (unsigned) n_stream }, { 256, 1, 1 }, 0, [&]() {
        lightning_indexer_kernel_wide<D, H>(q.p, (const char *) k.p, W, m.p, d2.p, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk, nbk3, nbw1, nbw3, nbm1, nbm3, 1, fill);
    });
    size_t bad = 0, open = 0, untouched = 0;
    for (size_t i = 0; i < d1.n; ++i) {
        bad += memcmp(d1.p + i, d2.p + i, 4) != 0; open += std::isfinite(d2.p[i]) && d2.p[i] != 0.0f; untouched += d2.p[i] == -7.0f;
    }
    printf("%4d keys, %4d words, %d streams, %s weights: %s (%zu of %zu scores above 0)\n", n_kv, n_batch, n_stream, weights ? "own  " : "equal", bad || untouched ? "DIFFERENT" : "same bits", open, d1.n);
    return bad == 0 && untouched == 0 && open > d1.n/8;
}

int main(int, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    return check(atoi(v[1]), atoi(v[2]), atoi(v[3]), atoi(v[4]) != 0, atoi(v[5])) ? 0 : 1;
}
