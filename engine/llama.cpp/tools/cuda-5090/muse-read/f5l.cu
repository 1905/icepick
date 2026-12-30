// long <gate.q4k> <up.q4k> <x.f32> <nk> <rows>: times and errors of the kernels in long.cuh on real matrices, against exact sums on the CPU
#include <cuda.h>
#include <dlfcn.h>
#include "f5l.cuh"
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
// the inputs as block_fp4_mmq [256 values][columns] and what they stand for
static void inputs(const std::vector<float> & x, const int nk, const int nc, const int pad, std::vector<uint8_t> & y, std::vector<float> & ys, std::vector<float> & back) {
    const int np = nk/256; y.assign(size_t(np)*nc*144 + size_t(pad)*144, 0); ys.assign(nc, 0); back.assign(x.size(), 0); std::vector<double> T(128); for (int c = 0; c < 128; ++c) T[c] = c == 127 ? 1e30 : ue4m3(c);
    for (int j = 0; j < nc; ++j) { const float * v = &x[size_t(j)*nk]; float m = 0; for (int k = 0; k < nk; ++k) m = std::max(m, std::fabs(v[k])); const float s = ys[j] = m > 0 ? m/(6*448.0f) : 1.0f;
        for (int k = 0; k < nk; k += 16) { double a = 0; for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs((double) v[k + i])); const int d = std::min<int>(126, std::lower_bound(T.begin(), T.end(), a/6/s) - T.begin()); uint8_t * b = &y[(size_t(k/256)*nc + j)*144]; const int q = (k % 256)/16; b[q] = d;
            for (int i = 0; i < 16; ++i) { const double z = d ? std::fabs(v[k + i])/s/T[d] : 0; int c = 0; while (c < 7 && z > (E2M1[c] + E2M1[c + 1])/2) ++c; if (v[k + i] < 0) c |= 8; b[16 + q*8 + i%8] |= c << (i < 8 ? 0 : 4); back[size_t(j)*nk + k + i] = s*T[d]*e2m1(c); } } }
}
struct bdata { std::vector<char> w[2]; std::vector<float> x; int nk, nr, nc; std::vector<int> ri, ci; std::vector<double> ref[2]; char * dw[2]; float * dx, * dst, * part; char * y; float * dys; size_t ny; int nsm; };
static void run(bdata & D, const char * name, bool glu) {
    l8_params p = {}; p.w[0] = glu ? D.dw[1] : D.dw[0]; p.w_gate = glu ? D.dw[0] : nullptr; p.dst[0] = D.dst; p.stride[0] = D.nr; const int nti = D.nr/(glu ? L8_I/2 : L8_I); for (int k = 0; k < L8_NSEG; ++k) p.end[k] = nti;
    p.y = D.y; p.y_scale = D.dys; p.part = D.part; p.row_bytes = int64_t(D.nk)/64*36; p.nstages = D.nk/L8_K; p.ntj = (D.nc + L8_J - 1)/L8_J; p.ncols = D.nc; p.nteams = std::min(D.nsm/p.ntj, nti*p.nstages/L8_KO); const int nb = p.nteams*p.ntj;
    { typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
      static_assert(sizeof(l8_map) == sizeof(CUtensorMap), "bad map"); static enc_t enc = (enc_t) dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled"); if (!enc) { printf("no cuTensorMapEncodeTiled\n"); exit(1); }
      const auto make = [&](l8_map & m, const char * w) { const cuuint64_t dim[2] = { (cuuint64_t) p.row_bytes, (cuuint64_t) D.nr }, str[1] = { (cuuint64_t) p.row_bytes }; const cuuint32_t box[2] = { L8_SR, (cuuint32_t) (glu ? L8_I/2 : L8_I) }, one[2] = { 1, 1 };
          const CUresult e = enc((CUtensorMap *) &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *) w, dim, str, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); if (e) { printf("map error %d\n", (int) e); exit(1); } };
      make(p.map[0], p.w[0]); if (glu) make(p.map_gate, p.w_gate); }
    static int * flag = nullptr; if (!flag) { CK(cudaMalloc(&flag, 4*L8_NW*1024)); CK(cudaMemset(flag, 0, 4*L8_NW*1024)); } p.flag = flag;
    const auto kernel = glu ? mul_mat_f5<true> : mul_mat_f5<false>; CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L8_NBYTES_SHARED)); cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, kernel));
    cudaEvent_t e[2]; for (auto & x : e) CK(cudaEventCreate(&x)); std::vector<float> tq(1, 0.f), tm, tj(1, 0.f);
    for (int r = 0; r < 12; ++r) { CK(cudaEventRecord(e[0])); kernel<<<nb, L8_NW*32, L8_NBYTES_SHARED>>>(p); CK(cudaEventRecord(e[1])); CK(cudaGetLastError()); CK(cudaEventSynchronize(e[1])); float b; CK(cudaEventElapsedTime(&b, e[0], e[1])); tm.push_back(b*1000); }
    for (auto * v : { &tq, &tm, &tj }) std::sort(v->begin(), v->end());
    std::vector<float> out(size_t(D.nr)*D.nc); CK(cudaMemcpy(out.data(), D.dst, out.size()*4, cudaMemcpyDeviceToHost));
    double se = 0, sy = 0, worst = 0; const size_t nci = D.ci.size();
    for (size_t a = 0; a < D.ri.size(); ++a) for (size_t b = 0; b < nci; ++b) {
        const double v0 = D.ref[0][a*nci + b], v1 = D.ref[1][a*nci + b], y = glu ? v0/(1 + exp(-v0))*v1 : v0, z = out[size_t(D.ci[b])*D.nr + D.ri[a]];
        se += (z - y)*(z - y); sy += y*y; worst = std::max(worst, std::fabs(z - y)); if (!std::isfinite(z)) worst = 1e30; }
    const double prod = double(D.nr)*(glu ? 2 : 1)*D.nk*D.nc, us = tm[tm.size()/2];
    printf("%-34s regs %3d | stages %d of %5d B | products %8.1f us (best %8.1f) = %6.1f T/s | join %5.1f us | inputs %5.1f us | error %.6f %% worst %.3g\n", name, at.numRegs, L8_NSY, L8_NBYTES_SHARED, us, tm[0], prod/us*1e-6, tj[tj.size()/2], tq[tq.size()/2], 100*sqrt(se/sy), worst); fflush(stdout);
    for (auto & x : e) cudaEventDestroy(x);
}
int main(int argc, char ** argv) {
    if (argc < 6) return 2;
    bdata D; D.w[0] = file(argv[1]); D.w[1] = file(argv[2]); auto xb = file(argv[3]); D.nk = atoi(argv[4]); D.nr = atoi(argv[5]); D.nc = xb.size()/2/D.nk; D.x.resize(size_t(D.nc)*D.nk); for (size_t i = 0; i < D.x.size(); ++i) D.x[i] = h2f(((const uint16_t *) xb.data())[i]); // FP16 file
    const size_t rb = size_t(D.nk)/64*36; if (D.w[0].size() != rb*D.nr) { printf("bad size\n"); return 1; } const bool two = D.w[1].size() == rb*D.nr && !(argc > 6 && std::string(argv[6]) == "one");
    std::vector<uint8_t> yb; std::vector<float> ys, back; inputs(D.x, D.nk, D.nc, 2*L8_J, yb, ys, back);
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); D.nsm = pr.multiProcessorCount; printf("%s, %d SMs, %d values x %d rows x %d columns\n", pr.name, D.nsm, D.nk, D.nr, D.nc);
    for (int i = 0; i < 48; ++i) D.ri.push_back(int(int64_t(i)*7919 % D.nr)); for (int i = 0; i < 48; ++i) D.ci.push_back(int(int64_t(i)*389 % D.nc));
    for (int m = 0; m < 2; ++m) { D.ref[m].assign(D.ri.size()*D.ci.size(), 0); if (m && !two) break;
        for (size_t a = 0; a < D.ri.size(); ++a) { std::vector<double> w(D.nk); row((const uint8_t *) D.w[m].data() + D.ri[a]*rb, D.nk, w); for (size_t b = 0; b < D.ci.size(); ++b) { double s = 0; const float * x = &back[size_t(D.ci[b])*D.nk]; /* the rounded inputs: only the arithmetic of the kernel is judged */ for (int k = 0; k < D.nk; ++k) s += w[k]*x[k]; D.ref[m][a*D.ci.size() + b] = s; } } }
    for (int m = 0; m < 2; ++m) { CK(cudaMalloc(&D.dw[m], D.w[m].size() + 64)); CK(cudaMemcpy(D.dw[m], D.w[m].data(), D.w[m].size(), cudaMemcpyHostToDevice)); }
    CK(cudaMalloc(&D.dx, D.x.size()*4)); CK(cudaMemcpy(D.dx, D.x.data(), D.x.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&D.dst, size_t(D.nr)*D.nc*4));
    D.ny = yb.size(); CK(cudaMalloc(&D.y, D.ny)); CK(cudaMemcpy(D.y, yb.data(), D.ny, cudaMemcpyHostToDevice)); CK(cudaMalloc(&D.dys, ys.size()*4)); CK(cudaMemcpy(D.dys, ys.data(), ys.size()*4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&D.part, size_t(D.nsm)*2*L8_I*256*4));

    for (int glu = two ? 1 : 0; glu >= 0; --glu) { printf(glu ? "two matrices with SwiGLU\n" : "one matrix\n");
        run(D, "NVFP4, TMA rows", glu); }
    return 0;
}
