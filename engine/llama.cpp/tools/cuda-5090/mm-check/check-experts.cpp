// mul_mat_q_experts and mul_mat_q on random matrices and expert lists: every bit of the result must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

alignas(16) int data_mul_mat_q[32*1024];
alignas(16) int ids_dst_shared[1024];
char * emu_shared = (char *) data_mul_mat_q;

static float __fadd_rn(float a, float b) { return a + b; }
static float __fmul_rn(float a, float b) { return a*b; }

#include "mmq-experts-kernel.cuh"
#include "mmq-experts-flow-kernel.cuh"
#include "exact.h"

template <ggml_type type, int J, bool has_fusion>
static bool check(int nrows, int K, int n_expert, int ncols, int seed) {
    std::mt19937 rng(seed);
    using traits = ggml_cuda_type_traits<type>;
    const int nb = K/traits::qk;
    const size_t mat = (size_t) nrows*nb*traits::bs;
    exact<uint8_t> x(mat*n_expert), xg(has_fusion ? x.n : 1);
    exact<block_q8_1_mmq> y((size_t) ncols*(K/128) + (J*sizeof(block_q8_1_mmq) + 1023)/1024*1024/sizeof(block_q8_1_mmq)); // whole tiles in steps of 1,024 bytes, see src1_q8_1_padding
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (exact<uint8_t> * w : { &x, &xg }) for (size_t i = 0; i < w->n; ++i) w->p[i] = rng();
    for (size_t b = 0; b < (size_t) nrows*nb*n_expert; ++b) for (exact<uint8_t> * w : { &x, &xg }) { // no infinite scales
        if (w->n == 1) continue;
        uint8_t * p = w->p + b*traits::bs;
        const half d[2] = { __float2half(dist(rng)*0.01f), __float2half(dist(rng)*0.01f) };
        if (type == GGML_TYPE_Q6_K) memcpy(p + offsetof(block_q6_K, d), d, 2); else memcpy(p, d, 4);
    }
    for (size_t i = 0; i < y.n; ++i) {
        for (int k = 0; k < 4; ++k) if (type == GGML_TYPE_Q6_K) y.p[i].d4[k] = dist(rng)*0.02f; else y.p[i].ds4[k] = make_half2(dist(rng)*0.02f, dist(rng) - 0.5f);
        for (int k = 0; k < 128; ++k) y.p[i].qs[k] = (int8_t) (rng() % 255 - 127);
    }
    // the columns of each expert, cut into tiles, and some empty tiles
    std::vector<ggml_cuda_mm_id_tile_spec> ts;
    for (int e = 0, c = 0; e < n_expert; ++e) {
        const int end = e + 1 == n_expert ? ncols : std::min<int>(ncols, c + rng() % (2*ncols/n_expert + 1));
        for (; c < end; c += J) ts.push_back({ e, c, std::min(c + J, end), 0 }), c = std::min(c, end);
        c = end;
        if (e % 3 == 0) ts.push_back({ 0, 0, 0, 0 });
    }
    exact<ggml_cuda_mm_id_tile_spec> spec(ts.size()); std::copy(ts.begin(), ts.end(), spec.p);
    exact<int32_t> ids(ncols + J - 1); // any order of the results
    for (int i = 0; i < ncols + J - 1; ++i) ids.p[i] = i < ncols ? i : 0;
    std::shuffle(ids.p, ids.p + ncols, rng);

    exact<float> a((size_t) nrows*ncols), b(a.n);
    std::fill(a.p, a.p + a.n, -1.0f); std::fill(b.p, b.p + b.n, -1.0f);
    const int I = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8)/(has_fusion ? 2 : 1), nti = (nrows + I - 1)/I, ntj = ts.size();
    const uint3 one = init_fastdiv_values(1);
    const emu_idx grid = has_fusion ? emu_idx { (unsigned) ntj, (unsigned) nti, 1 } : emu_idx { (unsigned) (ntj*nti), 1, 1 };
    emu_launch(grid, { 32, 8, 1 }, sizeof(data_mul_mat_q), [&]() {
        mul_mat_q<type, J, false, GGML_PREC_Q8, has_fusion>((const char *) x.p, (const char *) xg.p, (const int *) y.p, ids.p, spec.p, a.p, nullptr, nullptr,
            GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr, init_fastdiv_values(nb), nrows, ncols, nb, ncols, nrows, one, one, nrows*nb, 0, 0, one, one, 0, 0, 0,
            init_fastdiv_values(ntj), make_uint3(0, 0, 0), GGML_TYPE_F32);
    });
    emu_launch({ (unsigned) ntj, (unsigned) nti, 1 }, { 32, 8, 1 }, sizeof(data_mul_mat_q), [&]() {
        mul_mat_q_experts<type, J, has_fusion>((const char *) x.p, (const char *) xg.p, (const int *) y.p, ids.p, spec.p, b.p, GGML_GLU_OP_SWIGLU, 0.0f,
            nb, nrows, nb, ncols, nrows, nrows*nb, GGML_TYPE_F32, /*prefetch =*/ true);
    });
    size_t flow = 0;
    if constexpr (type == GGML_TYPE_Q4_K) {
        exact<float> c(a.n);
        std::fill(c.p, c.p + c.n, -1.0f);
        emu_launch({ (unsigned) ntj, (unsigned) nti, 1 }, { 32, 8, 1 }, mmq_experts_flow_nbytes_shared(J), [&]() {
            mul_mat_q_experts_flow<J, has_fusion>((const char *) x.p, (const char *) xg.p, (const int *) y.p, ids.p, spec.p, c.p, GGML_GLU_OP_SWIGLU, 0.0f,
                nb, nrows, nb, ncols, nrows, nrows*nb, GGML_TYPE_F32, /*prefetch =*/ true);
        });
        for (size_t i = 0; i < a.n; ++i) { flow += memcmp(&a.p[i], &c.p[i], 4) != 0; }
        printf("  experts-flow: %s\n", flow ? "DIFFERENT" : "same bits");
    }
    size_t bad = flow, unset = 0;
    for (size_t i = 0; i < a.n; ++i) { bad += memcmp(&a.p[i], &b.p[i], 4) != 0; unset += a.p[i] == -1.0f; }
    printf("%s, %s, %d rows x k %d, %d experts, %d columns in %d tiles of %d: %s\n", ggml_type_name(type), has_fusion ? "gate and up" : "one matrix", nrows, K, n_expert, ncols, ntj, J,
        bad ? "DIFFERENT" : unset ? "NOT ALL WRITTEN" : "same bits");
    return bad + unset == 0;
}

const char * ggml_type_name(ggml_type t) { return t == GGML_TYPE_Q4_K ? "Q4_K" : t == GGML_TYPE_Q5_K ? "Q5_K" : "Q6_K"; }

int main(int, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true;
    switch (atoi(argv[1])) {
        case 0: ok = check<GGML_TYPE_Q4_K, 32, true >(128, 512, 4, 150, 1) & check<GGML_TYPE_Q4_K, 16, true >(256, 256, 3, 40, 2); break;
        case 1: ok = check<GGML_TYPE_Q5_K, 32, true >(128, 512, 4, 150, 3) & check<GGML_TYPE_Q5_K, 24, false>(256, 256, 3, 90, 4); break;
        case 2: ok = check<GGML_TYPE_Q6_K, 32, false>(256, 512, 4, 150, 5) & check<GGML_TYPE_Q6_K, 24, false>(128, 512, 3, 70, 6) & check<GGML_TYPE_Q6_K, 16, false>(128, 1024, 3, 40, 9); break;
        case 3: ok = check<GGML_TYPE_Q5_K, 32, false>(256, 512, 5, 200, 7) & check<GGML_TYPE_Q4_K, 24, true >(128, 256, 3, 70, 8); break;
        case 4: ok = check<GGML_TYPE_Q4_K, 32, false>(128, 512, 3, 65, 10) & check<GGML_TYPE_Q4_K, 16, false>(128, 256, 2, 17, 11) & check<GGML_TYPE_Q4_K, 24, true>(64, 2048, 2, 25, 12); break;
    }
    return ok ? 0 : 1;
}
