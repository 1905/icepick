#include "kernel-ahead.cuh"
#include "common-context.cuh"

#include "../ggml-icepick.h"

#include <crt/host_runtime.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// the names of the kernels, without the part that differs from build to build. Made by tools/cuda-5090/first-kernels.py
static const char * const kernel_names[] = {
#include "qwen4-kernels.inc"
};

// every kernel of this library: its name, and the function on the host that stands for it. Filled before main() starts
static std::vector<std::pair<const char *, const void *>> & all_kernels() {
    static auto * v = new std::vector<std::pair<const char *, const void *>>;
    return *v;
}

// The code that nvcc makes for each file registers its kernels with this function. The linker sends the calls here (--wrap).
// Weak: a build can have another one, then nothing is loaded ahead.
extern "C" __attribute__((weak)) void __real___cudaRegisterFunction(void **, const char *, char *, const char *, int, uint3 *, uint3 *, dim3 *, dim3 *, int *);
extern "C" __attribute__((weak)) void __wrap___cudaRegisterFunction(void ** handle, const char * host, char * fun, const char * name, int limit, uint3 * tid, uint3 * bid, dim3 * bdim, dim3 * gdim, int * wsize) {
    all_kernels().emplace_back(name, host);
    __real___cudaRegisterFunction(handle, host, fun, name, limit, tid, bid, bdim, gdim, wsize);
}

// A name in a file has the length and the hash of the file in it: 42_INTERNAL_0bf0a143_11_binbcast_cu_6840010b becomes @
static std::string plain_name(const char * name) {
    static const char mark[] = "_INTERNAL_";
    std::string res;
    while (const char * p = strstr(name, mark)) {
        const char * digits = p;
        while (digits > name && digits[-1] >= '0' && digits[-1] <= '9') {
            --digits;
        }
        const size_t n = strtoul(digits, nullptr, 10);
        if (digits == p || n < sizeof(mark) || n > strlen(p)) {
            break;
        }
        res.append(name, digits - name);
        res += '@';
        name = p + n;
    }
    return res + name;
}

namespace {
struct loader {
    std::thread       thread;
    std::atomic<bool> stop{false};
    std::atomic<bool> done{false};
    std::atomic<int>  n_loaded{0};
    std::atomic<int>  n_missing{0};
    std::atomic<int>  ms{0};
    std::atomic<bool> blas_ok{false};
    std::atomic<int>  blas_ms{0};

    std::mutex                       mutex;
    std::unordered_set<const void *> loaded;
    std::vector<const void *>        late; // used first after the thread was done, and not loaded by it

    // at the end of the process, before the CUDA runtime ends
    ~loader() {
        stop = true;
        if (thread.joinable()) {
            thread.join();
        }
    }
};
}

static std::atomic<loader *> the_loader{nullptr};

static bool kernels_off() {
    static const bool off = icepick_off("kernel-ahead") || all_kernels().empty();
    return off;
}

static bool blas_off() {
    static const bool off = icepick_off("blas-ahead");
    return off;
}

static int ms_since(const std::chrono::steady_clock::time_point t0) {
    return (int) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

// The first call of cuBLAS sets up the library and loads its own kernels. A prompt of 17 tokens or more needs it for the F32 and BF16
// products, whose order of the sums only cuBLAS knows. Here they run once with the sizes of the model on memory of their own, whose values do not matter.
// The handle is never destroyed: that would wait for the whole device, and it is not allowed while a graph is captured.
static bool first_blas_calls(const int max_rows, const std::atomic<bool> & stop) {
    static const struct { bool bf16; int64_t n_out; int64_t n_in; } products[] = {
        { false,  256, 2048 }, // the scores of the experts
        { false,    1, 2048 }, // the share of the shared expert
        { true,   128, 2048 }, // the keys and queries of the look back
        { true,   512, 2048 },
        { true,  2048, 2048 }, // the word memory
        { true,  8192, 2048 },
    };
    cublasHandle_t handle = nullptr;
    cudaStream_t   stream = nullptr;
    void *         mem    = nullptr;
    constexpr size_t size_w = 32*1024*1024; // the largest matrix, and as much for the rows and for the result
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cudaMalloc(&mem, 3*size_w) != cudaSuccess) {
        return false;
    }
    bool ok = cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS && cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH) == CUBLAS_STATUS_SUCCESS &&
        cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS && cudaMemsetAsync(mem, 0, 3*size_w, stream) == cudaSuccess;

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const char * w = (const char *) mem;
    const char * x = w + size_w;
    float *      y = (float *) (w + 2*size_w);
    for (const int64_t rows : { 4, 40, 93, 256, 1024 }) {
        for (const auto & p : products) {
            const size_t ts = p.bf16 ? sizeof(nv_bfloat16) : sizeof(float);
            if (!ok || stop || rows > max_rows || p.n_out*p.n_in*ts > size_w || rows*p.n_in*ts > size_w || rows*p.n_out*sizeof(float) > size_w) {
                continue;
            }
            ok = (p.bf16 ?
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, p.n_out, rows, p.n_in, &alpha, w, CUDA_R_16BF, p.n_in, x, CUDA_R_16BF, p.n_in,
                    &beta, y, CUDA_R_32F, p.n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) :
                cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, p.n_out, rows, p.n_in, &alpha, (const float *) w, p.n_in, (const float *) x, p.n_in,
                    &beta, y, p.n_out)) == CUBLAS_STATUS_SUCCESS;
        }
    }
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
    cudaFree(mem);
    return ok;
}

static void load_kernels(loader & l, const int device) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unordered_multimap<std::string, const void *> by_name; // a kernel of a header exists once in each file that launches it
    for (const auto & [name, host] : all_kernels()) {
        by_name.emplace(plain_name(name), host);
    }
    const bool have_device = cudaSetDevice(device) == cudaSuccess;
    if (!kernels_off() && have_device) {
        for (const char * name : kernel_names) {
            if (l.stop) {
                break;
            }
            const auto [begin, end] = by_name.equal_range(name);
            if (begin == end) {
                l.n_missing++;
            }
            // ref: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html#forcing-a-module-to-load-eagerly-at-runtime
            for (auto it = begin; it != end; ++it) {
                cudaFuncAttributes attr;
                if (cudaFuncGetAttributes(&attr, it->second) != cudaSuccess) {
                    l.n_missing++;
                    continue;
                }
                l.n_loaded++;
                std::lock_guard<std::mutex> lock(l.mutex);
                l.loaded.insert(it->second);
            }
        }
    }
    l.ms = ms_since(t0);

    if (!blas_off() && !l.stop && have_device) {
        const auto t1 = std::chrono::steady_clock::now();
        l.blas_ok = first_blas_calls(1024, l.stop);
        l.blas_ms = ms_since(t1);
    }
    (void) cudaGetLastError(); // of this thread, an error here changes nothing but the time of the first use
    l.done = true;
}

void ggml_cuda_kernel_ahead(const int device) {
    if (kernels_off() && blas_off()) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, [&]() {
        static loader l;
        the_loader = &l;
        l.thread = std::thread(load_kernels, std::ref(l), device);
    });
}

void ggml_cuda_kernel_ahead_first_use(const void * kernel) {
    loader * l = the_loader;
    if (l != nullptr && l->done && !kernels_off()) {
        std::lock_guard<std::mutex> lock(l->mutex);
        if (l->loaded.count(kernel) == 0) {
            l->late.push_back(kernel);
        }
    }
}

void ggml_cuda_kernel_ahead_log() {
    loader * l = the_loader;
    if (l == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(l->mutex);
    if (!l->done) {
        return;
    }
    // at the end of each context: the first one belongs to the trial run that measures the memory, whose log nobody sees
    GGML_LOG_INFO("icepick: kernel-ahead: %d kernels loaded ahead in %d ms, %d not found, %zu others used later\n",
            l->n_loaded.load(), l->ms.load(), l->n_missing.load(), l->late.size());
    GGML_LOG_INFO("icepick: blas-ahead: %s after %d ms\n", l->blas_ok ? "done" : "not done", l->blas_ms.load());
    for (const void * host : l->late) {
        for (const auto & [name, h] : all_kernels()) {
            if (h == host) {
                GGML_LOG_INFO("icepick: kernel-ahead: used later: %s\n", plain_name(name).c_str());
            }
        }
    }
    l->late.clear();
}
