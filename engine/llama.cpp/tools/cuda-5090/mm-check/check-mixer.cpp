// The kernels of a mixer for prompt blocks (qwen4-prompt-kernel.cuh) against plain loops on random values: every bit must be the same.
#include "emu.h"
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

static float __fmul_rn(float a, float b) { return a*b; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fadd_rz(float a, float b) { // toward zero
    const double s = (double) a + (double) b; // exact for the values here
    const float  f = (float) s;
    return std::fabs((double) f) > std::fabs(s) ? std::nextafterf(f, 0.0f) : f;
}
static int __float_as_int(float x) { int i; memcpy(&i, &x, 4); return i; }

alignas(16) float4 data_qwen4_prompt[48*1024/16];
char * emu_shared = (char *) data_qwen4_prompt;

#include "unary.cuh"
#include "qwen4-prompt-kernel.cuh"
#include "exact.h"

static constexpr int E = QWEN4_P_EMBD, HC = QWEN4_P_HC, LO = QWEN4_P_LO, N_DOWN = LO + HC;

struct stats { size_t bad = 0, all = 0; };
static void same(stats & s, const void * a, const void * b, size_t n) { s.bad += memcmp(a, b, n) != 0; s.all++; }

// the rows as quantize_mmq_q8_1 makes them, for one row of ne values
static void rows_of(const float * x, int ne, block_q8_1_mmq * y, int n_tokens, int it) {
    for (int b = 0; b < ne/32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[32*b + i]));
        const float d_inv = 127.0f/amax;
        block_q8_1_mmq & o = y[(size_t) (b/4)*n_tokens + it];
        o.d4[b % 4] = 1.0f/d_inv;
        for (int i = 0; i < 32; ++i) { const float v = x[32*b + i]*d_inv; o.qs[32*(b % 4) + i] = std::isnan(v) ? 0 : (int8_t) roundf(v); }
    }
}

static bool check(int n, int nsm, bool in_place, bool weight, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    exact<float> x((size_t) E*n), old((size_t) E*HC*n), res(old.n), post((size_t) HC*n), gamma((size_t) E*HC), fac((size_t) HC*n), down((size_t) N_DOWN*n), lo(down.n), dst((size_t) E*n);
    for (size_t i = 0; i < x.n; ++i) x.p[i] = i/32 % 37 == 5 ? 0.0f : dist(rng);
    for (size_t i = 0; i < old.n; ++i) old.p[i] = i/32 % 41 == 7 ? 0.0f : dist(rng)*std::exp2(float((int) (rng() % 9) - 4));
    for (size_t i = 0; i < post.n; ++i) post.p[i] = dist(rng);
    for (size_t i = 0; i < gamma.n; ++i) gamma.p[i] = 1.0f + 0.3f*dist(rng);
    for (size_t i = 0; i < down.n; ++i) down.p[i] = i/32 % 29 == 3 ? 0.0f : 3.0f*dist(rng);
    exact<block_q8_0> up((size_t) E*HC*LO/32);
    for (size_t i = 0; i < up.n; ++i) { up.p[i].d = __float2half((0.5f + 0.5f*std::fabs(dist(rng)))*0.003f); for (int k = 0; k < 32; ++k) up.p[i].qs[k] = (int8_t) (rng() % 255 - 127); }
    stats s_res, s_down, s_lo, s_up, s_dst, s_next;
    const float eps = 1e-6f;

    // the residual update, the norm and the rows for the down matmul
    std::vector<float> ref_res(old.p, old.p + old.n);
    if (in_place) memcpy(res.p, old.p, old.n*4);
    exact<block_q8_1_mmq> y((size_t) n*E*HC/128);
    memset(y.p, 0x33, y.n*sizeof(block_q8_1_mmq));
    emu_launch({ (unsigned) std::min(n, nsm), 1, 1 }, { 512, 1, 1 }, 256, [&]() {
        qwen4_prompt_norm<true>(x.p, in_place ? res.p : old.p, post.p, gamma.p, res.p, fac.p, y.p, E, n, E, E, E*HC, HC, E, E, E*HC, 1.0f, 2.0f, eps, true, (const char *) up.p, (const char *) up.p + 4096, 4096, 8192);
    });
    std::vector<block_q8_1_mmq> ref_y(y.n);
    std::vector<float> xn(old.n), row(E*HC);
    for (int it = 0; it < n; ++it) {
        for (int ih = 0; ih < HC; ++ih) {
            const float p = 2.0f*(1.0f/(1.0f + expf(-(1.0f*post.p[it*HC + ih]))));
            double sum = 0.0;
            for (int i = 0; i < E; ++i) {
                float & v = ref_res[((size_t) it*HC + ih)*E + i];
                v = fmaf(x.p[(size_t) it*E + i], p, v);
                sum += (double) v*v;
            }
            const float f = fac.p[it*HC + ih];
            if (std::fabs(f*std::sqrt(sum/E + eps) - 1.0) > 1e-6) { printf("the factor of token %d stream %d is wrong: %g\n", it, ih, f); return false; }
            for (int i = 0; i < E; ++i) xn[((size_t) it*HC + ih)*E + i] = row[ih*E + i] = (f*ref_res[((size_t) it*HC + ih)*E + i])*gamma.p[ih*E + i];
        }
        rows_of(row.data(), E*HC, ref_y.data(), n, it);
    }
    for (size_t i = 0; i < res.n; ++i) same(s_res, &res.p[i], &ref_res[i], 4);
    for (size_t i = 0; i < y.n; ++i) same(s_down, &y.p[i], &ref_y[i], sizeof(block_q8_1_mmq));

    // the kernel with one stream per block
    if (!in_place) {
        exact<float> f2(fac.n), r2(res.n); exact<block_q8_1_mmq> y2(y.n);
        emu_launch({ HC, (unsigned) n, 1 }, { 512, 1, 1 }, 256, [&]() {
            qwen4_prompt_norm_lane<true>(x.p, old.p, post.p, gamma.p, r2.p, f2.p, y2.p, E, n, E, E, E*HC, HC, E, E, E*HC, 1.0f, 2.0f, eps, true, nullptr, nullptr, 0, 0);
        });
        for (size_t i = 0; i < y.n; ++i) same(s_down, &y2.p[i], &ref_y[i], sizeof(block_q8_1_mmq));
        for (size_t i = 0; i < res.n; ++i) same(s_res, &r2.p[i], &ref_res[i], 4);
        for (size_t i = 0; i < fac.n; ++i) same(s_down, &f2.p[i], &fac.p[i], 4);
    }

    // without a residual update in front
    {
        exact<float> f2(fac.n); exact<block_q8_1_mmq> y2(y.n);
        emu_launch({ (unsigned) std::min(n, nsm), 1, 1 }, { 512, 1, 1 }, 256, [&]() {
            qwen4_prompt_norm<false>(nullptr, res.p, nullptr, gamma.p, nullptr, f2.p, y2.p, E, n, 0, E, E*HC, 0, E, 0, 0, 1.0f, 1.0f, eps, false, nullptr, nullptr, 0, 0);
        });
        for (size_t i = 0; i < y.n; ++i) same(s_down, &y2.p[i], &ref_y[i], sizeof(block_q8_1_mmq));
        for (size_t i = 0; i < fac.n; ++i) same(s_down, &f2.p[i], &fac.p[i], 4);
    }

    // the low-rank part
    std::vector<float> ref_lo(down.n), silu(LO);
    exact<block_q8_1_mmq> yl((size_t) n*LO/128);
    std::vector<block_q8_1_mmq> ref_yl(yl.n);
    for (int it = 0; it < n; ++it) {
        for (int i = 0; i < N_DOWN; ++i) ref_lo[it*N_DOWN + i] = 0.25f*down.p[it*N_DOWN + i] + 0.0f;
        for (int i = 0; i < LO; ++i) { const float v = ref_lo[it*N_DOWN + i]; silu[i] = v/(1.0f + expf(-v)); }
        rows_of(silu.data(), LO, ref_yl.data(), n, it);
    }
    qwen4_prompt_lo_params lp = {};
    lp.down = down.p; lp.lo = lo.p; lp.rows = yl.p; lp.n_down = N_DOWN; lp.n_tokens = n; lp.s_down = lp.s_lo = N_DOWN; lp.scale = 0.25f; lp.round_fast = true;
    emu_launch({ (unsigned) (n + 3)/4, 1, 1 }, { 256, 1, 1 }, 0, [&]() { qwen4_prompt_lo<true>(lp); });
    for (size_t i = 0; i < lo.n; ++i) same(s_lo, &lo.p[i], &ref_lo[i], 4);
    for (size_t i = 0; i < yl.n; ++i) same(s_up, &yl.p[i], &ref_yl[i], sizeof(block_q8_1_mmq));

    // the up matmul, the gate and the mean
    exact<block_q8_1_mmq> next((size_t) n*E/128);
    std::fill(dst.p, dst.p + dst.n, -7.0f);
    qwen4_prompt_mix_params p = {};
    p.up = (const char *) up.p; p.y = yl.p; p.residual = res.p; p.factors = fac.p; p.gamma = gamma.p; p.dst = dst.p; p.rows = next.p;
    p.s_r1 = E; p.s_r2 = E*HC; p.s_gamma = E; p.s_dst = E; p.n_tokens = n; p.n_rows = n; p.scale = 0.25f; p.zero = 0.0f; p.round_fast = true; p.up_is_weight = weight;
    const int nparts = std::max(1, std::min(2*nsm/(E/QWEN4_P_MIX_VALUES), (n + QWEN4_P_MIX_COLS - 1)/QWEN4_P_MIX_COLS));
    emu_launch({ (unsigned) E/QWEN4_P_MIX_VALUES, (unsigned) nparts, 1 }, { 32, 8, 1 }, sizeof(qwen4_prompt_mix_shared), [&]() { qwen4_prompt_mix(p); });
    std::vector<float> ref_dst(dst.n);
    std::vector<block_q8_1_mmq> ref_next(next.n);
    for (int it = 0; it < n; ++it) {
        for (int i = 0; i < E; ++i) {
            float sum = 0.0f;
            for (int ih = 0; ih < HC; ++ih) {
                float gate = 0.0f;
                for (int b = 0; b < LO/32; ++b) {
                    const block_q8_0 & w = up.p[((size_t) ih*E + i)*LO/32 + b];
                    const block_q8_1_mmq & q = ref_yl[(size_t) (b/4)*n + it];
                    int c = 0;
                    for (int k = 0; k < 32; ++k) c += w.qs[k]*q.qs[32*(b % 4) + k];
                    gate += c*__half2float(w.d)*q.d4[b % 4];
                }
                sum = fmaf(xn[((size_t) it*HC + ih)*E + i], 1.0f/(1.0f + expf(-gate)), sum);
            }
            ref_dst[(size_t) it*E + i] = 0.25f*sum;
        }
        rows_of(&ref_dst[(size_t) it*E], E, ref_next.data(), n, it);
    }
    for (size_t i = 0; i < dst.n; ++i) same(s_dst, &dst.p[i], &ref_dst[i], 4);
    for (size_t i = 0; i < next.n; ++i) same(s_next, &next.p[i], &ref_next[i], sizeof(block_q8_1_mmq));

    bool ok = true;
    printf("%4d tokens, %3d SMs, residual %s:", n, nsm, in_place ? "in place" : "to a new place");
    for (auto & e : { std::make_pair("residual", &s_res), std::make_pair("rows down", &s_down), std::make_pair("low", &s_lo), std::make_pair("rows up", &s_up), std::make_pair("mean", &s_dst), std::make_pair("rows of the mean", &s_next) }) {
        if (e.second->bad) printf(" %s DIFFERENT (%zu of %zu)", e.first, e.second->bad, e.second->all);
        ok &= e.second->bad == 0 && e.second->all > 0;
    }
    printf("%s\n", ok ? " same bits" : "");
    return ok;
}

// the output of a gated delta net and the two gated products
static bool check_gates(int n, int heads, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int D = 128, sg = 3*D;
    exact<float> x((size_t) D*heads*n), g((size_t) sg*heads*n), w(D), a(x.n);
    for (size_t i = 0; i < x.n; ++i) x.p[i] = i/32 % 37 == 5 ? 0.0f : dist(rng)*std::exp2(float((int) (rng() % 9) - 4));
    for (size_t i = 0; i < g.n; ++i) g.p[i] = 2.0f*dist(rng);
    for (size_t i = 0; i < w.n; ++i) w.p[i] = 1.0f + 0.3f*dist(rng);
    const int NE = D*heads;
    stats s_out, s_rows, s_gated, s_gated_rows;
    std::vector<float> ref(x.n);
    for (size_t r = 0; r < (size_t) heads*n; ++r) {
        float t[32], u[32];
        const float * v = x.p + r*D;
        for (int l = 0; l < 32; ++l) t[l] = 0.0f + (v[4*l]*v[4*l] + v[4*l + 1]*v[4*l + 1] + v[4*l + 2]*v[4*l + 2] + v[4*l + 3]*v[4*l + 3]);
        for (int o = 16; o > 0; o /= 2) { for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ o]; memcpy(t, u, sizeof(t)); }
        const float f = rsqrtf(t[0]/D + 1e-6f);
        for (int i = 0; i < D; ++i) ref[r*D + i] = ((f*v[i])*w.p[i])*(1.0f/(1.0f + expf(-g.p[r*sg + i])));
    }
    exact<block_q8_1_mmq> y((size_t) n*heads);
    std::vector<block_q8_1_mmq> ref_y(y.n);
    const auto rows = [&]() { for (int it = 0; it < n; ++it) rows_of(&ref[(size_t) it*NE], NE, ref_y.data(), n, it); };
    memcpy(a.p, x.p, x.n*4); // in place, as in the model
    emu_launch({ (unsigned) heads/8, (unsigned) n, 1 }, { 32, 8, 1 }, 0, [&]() { qwen4_prompt_norm_gate(a.p, w.p, g.p, a.p, y.p, D, 1e-6f, heads, n, D, NE, sg, (int64_t) sg*heads, true); });
    rows();
    for (size_t i = 0; i < a.n; ++i) same(s_out, &a.p[i], &ref[i], 4);
    for (size_t i = 0; i < y.n; ++i) same(s_rows, &y.p[i], &ref_y[i], sizeof(block_q8_1_mmq));
    for (int silu = 0; silu < 2; ++silu) {
        for (size_t i = 0; i < ref.size(); ++i) { const float z = g.p[i/D*sg + i % D]; ref[i] = (silu ? z/(1.0f + expf(-z)) : 1.0f/(1.0f + expf(-z)))*x.p[i]; }
        int l2 = 0; while ((1 << l2) < NE) ++l2;
        emu_launch({ (unsigned) ((x.n/4 + 255)/256), 1, 1 }, { 256, 1, 1 }, 0, [&]() { silu ? qwen4_prompt_gated<true>(g.p, x.p, a.p, y.p, x.n, 7, l2, n, sg, D, true) : qwen4_prompt_gated<false>(g.p, x.p, a.p, y.p, x.n, 7, l2, n, sg, D, false); });
        rows();
        for (size_t i = 0; i < a.n; ++i) same(s_gated, &a.p[i], &ref[i], 4);
        for (size_t i = 0; i < y.n; ++i) same(s_gated_rows, &y.p[i], &ref_y[i], sizeof(block_q8_1_mmq));
    }
    const bool ok = s_out.bad + s_rows.bad + s_gated.bad + s_gated_rows.bad == 0;
    printf("%4d tokens, %d heads, norm and gate: %s (%zu %zu | %zu %zu of %zu %zu)\n", n, heads, ok ? "same bits" : "DIFFERENT", s_out.bad, s_rows.bad, s_gated.bad, s_gated_rows.bad, s_out.all, s_rows.all);
    return ok;
}

int main(int c, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (c == 4) return check_gates(atoi(v[1]), atoi(v[2]), atoi(v[3])) ? 0 : 1;
    return check(atoi(v[1]), atoi(v[2]), atoi(v[3]) != 0, atoi(v[4]) != 0, atoi(v[5])) ? 0 : 1;
}
