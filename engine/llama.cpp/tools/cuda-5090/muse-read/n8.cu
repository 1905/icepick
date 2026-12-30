// long <gate.q4k> <up.q4k> <x.f32> <nk> <rows>: times and errors of the kernels in long.cuh on real matrices, against exact sums on the CPU
#include "l8l.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <string>
#define COMMA ,
#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); exit(1); } } while (0)
static std::vector<char> file(const char * f) { FILE * h = fopen(f, "rb"); if (!h) { printf("no %s\n", f); exit(1); } fseek(h, 0, SEEK_END); std::vector<char> b(ftell(h)); fseek(h, 0, SEEK_SET); if (fread(b.data(), 1, b.size(), h) != b.size()) exit(1); fclose(h); return b; }
static float h2f(uint16_t h) { const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023; const float v = e ? ldexpf(1024 + m, e - 25) : ldexpf(m, -24); return s ? -v : v; }
static const double E2M1[8] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
static double ue4m3(const int c) { const int e = (c >> 3) & 15, m = c & 7; return e ? ldexp(8 + m, e - 10) : ldexp(m, -9); }
static double e2m1(const int c) { return (c & 8 ? -1 : 1)*E2M1[c & 7]; }
// block_nvfp4: 4 scales, then per 16 values 8 bytes, value i in the low and value i + 8 in the high half
static void row(const uint8_t * b, int nk, std::vector<double> & w) {
    for (int s = 0; s < nk/64; ++s, b += 36) for (int q = 0; q < 4; ++q) for (int i = 0; i < 8; ++i) { const int v = b[4 + q*8 + i]; const double d = ue4m3(b[q]); w[s*64 + q*16 + i] = d*e2m1(v & 15); w[s*64 + q*16 + i + 8] = d*e2m1(v >> 4); }
}
struct bdata { std::vector<char> w[2]; std::vector<float> x; int nk, nr, nc; std::vector<int> ri, ci; std::vector<double> ref[2]; char * dw[2]; float * dx, * dst, * part; char * y; size_t ny; int nsm; };
template <int J, int FLOW> static void run(bdata & D, const char * name, bool glu) {
    l8_params p = {}; p.w[0] = glu ? D.dw[1] : D.dw[0]; p.w_gate = glu ? D.dw[0] : nullptr; p.dst[0] = D.dst; p.stride[0] = D.nr; const int nti = D.nr/(glu ? L8_I/2 : L8_I); for (int k = 0; k < L8_NSEG; ++k) p.end[k] = nti;
    p.y = D.y; p.part = D.part; p.row_bytes = int64_t(D.nk)/64*36; p.nstages = D.nk/L8_K; p.ntj = (D.nc + J - 1)/J; p.ncols = D.nc; p.nteams = std::min(D.nsm/p.ntj, nti*p.nstages); const int nb = p.nteams*p.ntj, SMEM = l8_nbytes_shared(J);
    static int * flag = nullptr; if (!flag) { CK(cudaMalloc(&flag, 4*L8_NW*1024)); CK(cudaMemset(flag, 0, 4*L8_NW*1024)); } p.flag = flag;
    if (size_t(p.ntj)*p.nstages*l8_nbytes_y(J) > D.ny) { printf("y too small\n"); exit(1); }
    const dim3 gq(p.ntj*J/8, (p.nstages + L8_QSTAGES - 1)/L8_QSTAGES);
    CK(cudaFuncSetAttribute(mul_mat_l8<J COMMA FLOW COMMA true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, mul_mat_l8<J COMMA FLOW COMMA true>));
    cudaEvent_t e[4]; for (auto & x : e) CK(cudaEventCreate(&x));
    std::vector<float> tq, tm, tj;
    for (int r = 0; r < 12; ++r) {
        CK(cudaEventRecord(e[0])); quantize_l8<J><<<gq, 256>>>(D.dx, D.nk, D.y, p.nstages, D.nc); CK(cudaEventRecord(e[1])); mul_mat_l8<J, FLOW, true><<<nb, L8_NW*32, SMEM>>>(p); CK(cudaEventRecord(e[2])); CK(cudaEventRecord(e[3]));
        CK(cudaGetLastError()); CK(cudaEventSynchronize(e[3])); float a, b; CK(cudaEventElapsedTime(&a, e[0], e[1])); CK(cudaEventElapsedTime(&b, e[1], e[2])); tq.push_back(a*1000); tm.push_back(b*1000); tj.push_back(0);
    }
    for (auto * v : { &tq, &tm, &tj }) std::sort(v->begin(), v->end());
    std::vector<float> out(size_t(D.nr)*D.nc); CK(cudaMemcpy(out.data(), D.dst, out.size()*4, cudaMemcpyDeviceToHost));
    double se = 0, sy = 0, worst = 0; const size_t nci = D.ci.size();
    for (size_t a = 0; a < D.ri.size(); ++a) for (size_t b = 0; b < nci; ++b) {
        const double v0 = D.ref[0][a*nci + b], v1 = D.ref[1][a*nci + b], y = glu ? v0/(1 + exp(-v0))*v1 : v0, z = out[size_t(D.ci[b])*D.nr + D.ri[a]];
        se += (z - y)*(z - y); sy += y*y; worst = std::max(worst, std::fabs(z - y)); if (!std::isfinite(z)) worst = 1e30; }
    const double prod = double(D.nr)*(glu ? 2 : 1)*D.nk*D.nc, us = tm[tm.size()/2];
    printf("%-34s regs %3d | stages %d of %5d B | products %8.1f us (best %8.1f) = %6.1f T/s | join %5.1f us | inputs %5.1f us | error %.4f %% worst %.3g\n", name, at.numRegs, l8_nstages_y(J), l8_nbytes_y(J), us, tm[0], prod/us*1e-6, tj[tj.size()/2], tq[tq.size()/2], 100*sqrt(se/sy), worst); fflush(stdout);
    for (auto & x : e) cudaEventDestroy(x);
}
int main(int argc, char ** argv) {
    if (argc < 6) return 2;
    bdata D; D.w[0] = file(argv[1]); D.w[1] = file(argv[2]); auto xb = file(argv[3]); D.nk = atoi(argv[4]); D.nr = atoi(argv[5]); D.nc = xb.size()/2/D.nk; D.x.resize(size_t(D.nc)*D.nk); for (size_t i = 0; i < D.x.size(); ++i) D.x[i] = h2f(((const uint16_t *) xb.data())[i]); // FP16 file
    const size_t rb = size_t(D.nk)/64*36; if (D.w[0].size() != rb*D.nr) { printf("bad size\n"); return 1; } const bool two = D.w[1].size() == rb*D.nr && !(argc > 6 && std::string(argv[6]) == "one");
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); D.nsm = pr.multiProcessorCount; printf("%s, %d SMs, %d values x %d rows x %d columns\n", pr.name, D.nsm, D.nk, D.nr, D.nc);
    for (int i = 0; i < 48; ++i) D.ri.push_back(int(int64_t(i)*7919 % D.nr)); for (int i = 0; i < 48; ++i) D.ci.push_back(int(int64_t(i)*389 % D.nc));
    for (int m = 0; m < 2; ++m) { D.ref[m].assign(D.ri.size()*D.ci.size(), 0); if (m && !two) break;
        for (size_t a = 0; a < D.ri.size(); ++a) { std::vector<double> w(D.nk); row((const uint8_t *) D.w[m].data() + D.ri[a]*rb, D.nk, w); for (size_t b = 0; b < D.ci.size(); ++b) { double s = 0; const float * x = &D.x[size_t(D.ci[b])*D.nk]; for (int k = 0; k < D.nk; ++k) s += w[k]*x[k]; D.ref[m][a*D.ci.size() + b] = s; } } }
    for (int m = 0; m < 2; ++m) { CK(cudaMalloc(&D.dw[m], D.w[m].size() + 64)); CK(cudaMemcpy(D.dw[m], D.w[m].data(), D.w[m].size(), cudaMemcpyHostToDevice)); }
    CK(cudaMalloc(&D.dx, D.x.size()*4)); CK(cudaMemcpy(D.dx, D.x.data(), D.x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&D.dst, size_t(D.nr)*D.nc*4));
    D.ny = (size_t(D.nc) + 256)*D.nk*13/8; CK(cudaMalloc(&D.y, D.ny)); CK(cudaMalloc(&D.part, size_t(D.nsm)*2*L8_I*256*4));

    for (int glu = two ? 1 : 0; glu >= 0; --glu) { printf(glu ? "two matrices with SwiGLU\n" : "one matrix\n");
        run<256, 0>(D, "INT8 of NVFP4, cols 256", glu); run<128, 0>(D, "INT8 of NVFP4, cols 128", glu); }
    return 0;
}
