// What the border between the CPU, the driver and the GPU costs on this host. No model, one GPU, ends by itself after about 60 s.
//   host-bench          everything, one line of text and one line of JSON per result (the JSON goes to host-bench.jsonl)
//   host-bench quick    2 s: tells a slow host from a good one, exit code 3 if one of the limits is missed
//   host-bench start    start-up and first use, in a process of its own
#include <cuda.h>
#include <cuda_runtime.h>

#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static constexpr size_t MiB = 1024*1024;
static double now() { // us
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CU(x) do { const auto e_ = (x); if (e_ != 0) { fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__, #x, (int) e_); exit(1); } } while (0)

static FILE * json = nullptr;
static void out(const std::string & name, double value, const char * unit, const std::string & note = "") {
    printf("%-58s %10.3f %-10s %s\n", name.c_str(), value, unit, note.c_str());
    fflush(stdout);
    if (json) { fprintf(json, "{\"name\": \"%s\", \"value\": %.4f, \"unit\": \"%s\", \"note\": \"%s\"}\n", name.c_str(), value, unit, note.c_str()); fflush(json); }
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }
static double largest(const std::vector<double> & v) { return v.empty() ? 0 : *std::max_element(v.begin(), v.end()); }

// ---- kernels
__global__ void k_empty(int) {}
__global__ void k_spin(long long ticks) { const long long t = clock64(); while (clock64() - t < ticks) {} }
__global__ void k_flag(volatile int * flag, int value) { if (blockIdx.x == 0 && threadIdx.x == 0) { *flag = value; } }
__global__ void k_read(const float4 * p, size_t n, float * sum) { // reads all of it, 16 bytes per load
    float4 s = make_float4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x*blockDim.x) { const float4 v = p[i]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
    if (s.x + s.y + s.z + s.w == 12345.0f) { *sum = s.x; }
}

// ---- memory
static void * map(size_t n, bool huge) {
    void * raw = mmap(nullptr, n + 2*MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) { perror("mmap"); exit(1); }
    void * p = (void *) (((uintptr_t) raw + 2*MiB - 1)/(2*MiB)*(2*MiB));
    madvise(p, n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    return p; // the few extra pages are never given back, the process is short
}
static void touch(void * p, size_t n) { for (size_t i = 0; i < n; i += 4096) { ((volatile char *) p)[i] = 1; } }

struct pin_times { double fill = 0, pin = 0, unpin = 0; }; // ms
enum pin_kind { ALLOC, ALLOC_DRIVER, REG_SMALL, REG_LARGE };
static pin_times pin_once(pin_kind kind, size_t n) {
    pin_times r; double t = now();
    if (kind == ALLOC || kind == ALLOC_DRIVER) {
        void * p = nullptr;
        if (kind == ALLOC) { CU(cudaHostAlloc(&p, n, cudaHostAllocDefault)); } else { CU(cuMemHostAlloc(&p, n, 0)); }
        r.pin = (now() - t)/1e3; t = now();
        if (kind == ALLOC) { CU(cudaFreeHost(p)); } else { CU(cuMemFreeHost(p)); }
        r.unpin = (now() - t)/1e3;
    } else {
        void * p = map(n, kind == REG_LARGE);
        touch(p, n); r.fill = (now() - t)/1e3; t = now();
        CU(cudaHostRegister(p, n, cudaHostRegisterDefault)); r.pin = (now() - t)/1e3; t = now();
        CU(cudaHostUnregister(p)); r.unpin = (now() - t)/1e3;
        munmap(p, n);
    }
    return r;
}
static const char * pin_name(pin_kind k) { return k == ALLOC ? "alloc" : k == ALLOC_DRIVER ? "alloc, driver API" : k == REG_SMALL ? "register, 4 KiB pages" : "register, large pages"; }

static void bench_pin(const char * when) {
    for (size_t size : { 1, 8, 64, 256 }) for (pin_kind k : { ALLOC, REG_SMALL, REG_LARGE }) {
        const pin_times first = pin_once(k, size*MiB);
        std::vector<double> pin, fill, unpin;
        for (int i = 0; i < (size > 64 ? 2 : 4); ++i) { const pin_times t = pin_once(k, size*MiB); pin.push_back(t.pin/size); fill.push_back(t.fill/size); unpin.push_back(t.unpin/size); }
        char note[160]; snprintf(note, sizeof(note), "again %.3f, fill %.3f, give back %.3f", median(pin), median(fill), median(unpin));
        out(std::string("pin ") + std::to_string(size) + " MiB, " + pin_name(k) + when, first.pin/size, "ms/MiB", note);
    }
}

// what other threads feel while one thread pins: a thread that needs new memory, and one that launches kernels
static void bench_stall(pin_kind kind, size_t size) {
    std::atomic<bool> stop { false }, ready { false };
    std::vector<double> gap_mem, gap_gpu;
    std::thread mem([&]() {
        while (!stop) { const double t = now(); void * p = mmap(nullptr, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); touch(p, 65536); munmap(p, 65536); gap_mem.push_back(now() - t); usleep(50); }
    });
    std::thread gpu([&]() {
        cudaStream_t s; CU(cudaSetDevice(0)); CU(cudaStreamCreate(&s));
        for (int i = 0; i < 100; ++i) k_empty<<<1, 1, 0, s>>>(0);
        CU(cudaStreamSynchronize(s)); ready = true;
        while (!stop) { const double t = now(); k_empty<<<1, 1, 0, s>>>(0); CU(cudaStreamSynchronize(s)); gap_gpu.push_back(now() - t); usleep(50); }
    });
    while (!ready) usleep(100);
    usleep(20000);
    const double base_mem = largest(gap_mem); (void) base_mem;
    std::vector<double> pins; for (int i = 0; i < 3; ++i) { pins.push_back(pin_once(kind, size).pin); usleep(20000); }
    stop = true; mem.join(); gpu.join();
    char note[160]; snprintf(note, sizeof(note), "pin took %.1f ms; median without: memory %.3f, launch + wait %.3f ms", largest(pins), median(gap_mem)/1e3, median(gap_gpu)/1e3);
    const std::string what = std::to_string(size/MiB) + " MiB, " + pin_name(kind);
    out("longest wait for new memory while pinning " + what, largest(gap_mem)/1e3, "ms", note);
    out("longest launch + wait while pinning " + what, largest(gap_gpu)/1e3, "ms");
}

static double gbs(size_t n, double us) { return n/us/1e3; }

static double read_speed(int rounds) { // of the memory of the GPU, GB/s. A locked memory clock shows here (bug 1266)
    const size_t n = 4096*MiB; void * p; float * sum; cudaStream_t s; cudaEvent_t a, b;
    CU(cudaMalloc(&p, n)); CU(cudaMalloc(&sum, 4)); CU(cudaStreamCreate(&s)); CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    CU(cudaMemsetAsync(p, 0, n, s));
    std::vector<double> v;
    for (int i = 0; i < rounds; ++i) {
        CU(cudaEventRecord(a, s)); k_read<<<170*8, 256, 0, s>>>((const float4 *) p, n/16, sum); CU(cudaEventRecord(b, s)); CU(cudaEventSynchronize(b));
        float ms; CU(cudaEventElapsedTime(&ms, a, b)); v.push_back(gbs(n, ms*1e3));
    }
    CU(cudaFree(p)); CU(cudaFree(sum)); CU(cudaStreamDestroy(s));
    return largest(v);
}

static double copy_speed(void * dst, const void * src, size_t n, cudaMemcpyKind kind, double * call = nullptr, int rounds = 5) {
    static cudaStream_t s = nullptr; if (!s) CU(cudaStreamCreate(&s));
    std::vector<double> all, calls;
    for (int i = 0; i < rounds; ++i) { const double t = now(); CU(cudaMemcpyAsync(dst, src, n, kind, s)); calls.push_back(now() - t); CU(cudaStreamSynchronize(s)); all.push_back(now() - t); }
    if (call) *call = median(calls);
    return median(all);
}

static void bench_copy() {
    const size_t n = 64*MiB; void * dev, * dev2, * pin; CU(cudaMalloc(&dev, n)); CU(cudaMalloc(&dev2, n)); CU(cudaHostAlloc(&pin, n, 0));
    char note[160]; double call;
    double us = copy_speed(pin, dev, n, cudaMemcpyDeviceToHost, &call); snprintf(note, sizeof(note), "the call %.0f us, all %.0f us", call, us); out("copy 64 MiB to pinned memory", gbs(n, us), "GB/s", note);
    us = copy_speed(dev, pin, n, cudaMemcpyHostToDevice, &call); snprintf(note, sizeof(note), "the call %.0f us, all %.0f us", call, us); out("copy 64 MiB from pinned memory", gbs(n, us), "GB/s", note);
    us = copy_speed(dev2, dev, n, cudaMemcpyDeviceToDevice, &call); snprintf(note, sizeof(note), "the call %.0f us, all %.0f us", call, us); out("copy 64 MiB on the device", gbs(n, us), "GB/s", note);
    { // a checkpoint on the device: 200 parts
        cudaStream_t s; CU(cudaStreamCreate(&s)); std::vector<double> v, c; const size_t part = n/200/4096*4096;
        for (int r = 0; r < 9; ++r) { const double t = now(); for (int i = 0; i < 200; ++i) CU(cudaMemcpyAsync((char *) dev2 + i*part, (char *) dev + i*part, part, cudaMemcpyDeviceToDevice, s)); c.push_back(now() - t); CU(cudaStreamSynchronize(s)); v.push_back(now() - t); }
        snprintf(note, sizeof(note), "the calls %.0f us", median(c)); out("a checkpoint on the device, 200 parts, 64 MiB", median(v)/1e3, "ms", note);
        v.clear(); c.clear();
        for (int r = 0; r < 9; ++r) { const double t = now(); for (int i = 0; i < 200; ++i) CU(cudaMemcpyAsync((char *) pin + i*part, (char *) dev + i*part, part, cudaMemcpyDeviceToHost, s)); c.push_back(now() - t); CU(cudaStreamSynchronize(s)); v.push_back(now() - t); }
        snprintf(note, sizeof(note), "the calls %.0f us", median(c)); out("a checkpoint to pinned memory, 200 parts, 64 MiB", median(v)/1e3, "ms", note);
        CU(cudaStreamDestroy(s));
    }
    for (int huge = 0; huge < 2; ++huge) for (int fresh = 1; fresh >= 0; --fresh) {
        std::vector<double> v, c; void * p = map(n, huge); touch(p, n);
        for (int r = 0; r < 4; ++r) { if (fresh) { munmap(p, n); p = map(n, huge); } double cl; v.push_back(copy_speed(p, dev, n, cudaMemcpyDeviceToHost, &cl, 1)); c.push_back(cl); }
        snprintf(note, sizeof(note), "the call %.1f ms, all %.1f ms", median(c)/1e3, median(v)/1e3);
        out(std::string("copy 64 MiB to normal memory, ") + (huge ? "large" : "4 KiB") + " pages, " + (fresh ? "new" : "used before"), gbs(n, median(v)), "GB/s", note);
        munmap(p, n);
    }
    // ckpt-card: page by page through one pinned block into new normal memory
    for (size_t page : { 1, 8, 32 }) for (int huge = 0; huge < 2; ++huge) {
        std::vector<double> v, one; cudaStream_t s; CU(cudaStreamCreate(&s));
        for (int r = 0; r < 3; ++r) {
            char * p = (char *) map(n, huge); const double t = now();
            for (size_t o = 0; o < n; o += page*MiB) { const double t1 = now(); CU(cudaMemcpyAsync(pin, (char *) dev + o, page*MiB, cudaMemcpyDeviceToHost, s)); CU(cudaStreamSynchronize(s)); memcpy(p + o, pin, page*MiB); one.push_back(now() - t1); }
            v.push_back(now() - t); munmap(p, n);
        }
        snprintf(note, sizeof(note), "one page %.2f ms, longest %.2f ms", median(one)/1e3, largest(one)/1e3);
        out("64 MiB through a pinned block of " + std::to_string(page) + " MiB, " + (huge ? "large" : "4 KiB") + " pages", gbs(n, median(v)), "GB/s", note); CU(cudaStreamDestroy(s));
    }
    for (size_t small : { 4096, 65536 }) { double cl; us = copy_speed(pin, dev, small, cudaMemcpyDeviceToHost, &cl, 200); snprintf(note, sizeof(note), "the call %.2f us", cl); out("copy " + std::to_string(small/1024) + " KiB to the host and wait", us, "us", note); }
    CU(cudaFree(dev)); CU(cudaFree(dev2)); CU(cudaFreeHost(pin));
}

struct built { cudaGraph_t g; cudaGraphExec_t e; std::vector<cudaGraphNode_t> nodes; };
static built make_graph(int n, int value) {
    built b; CU(cudaGraphCreate(&b.g, 0)); cudaGraphNode_t last = nullptr;
    for (int i = 0; i < n; ++i) {
        void * args[] = { &value }; cudaKernelNodeParams p = {}; p.func = (void *) k_empty; p.gridDim = dim3(1); p.blockDim = dim3(1); p.kernelParams = args;
        cudaGraphNode_t node; CU(cudaGraphAddKernelNode(&node, b.g, last ? &last : nullptr, last ? 1 : 0, &p)); last = node; b.nodes.push_back(node);
    }
    CU(cudaGraphInstantiate(&b.e, b.g, 0));
    return b;
}

// CPU time per call and time until the GPU is done, both per launch
static void timed(const std::string & name, int per, int rounds, cudaStream_t s, const std::function<void()> & call, const char * unit = "us") {
    std::vector<double> c, all; call(); CU(cudaStreamSynchronize(s));
    for (int r = 0; r < rounds; ++r) { const double t = now(); for (int i = 0; i < per; ++i) call(); c.push_back((now() - t)/per); CU(cudaStreamSynchronize(s)); all.push_back((now() - t)/per); }
    char note[80]; snprintf(note, sizeof(note), "with the GPU part %.2f", median(all)); out(name, median(c), unit, note);
}

static void bench_calls() {
    cudaStream_t s; CU(cudaStreamCreate(&s)); CUfunction f; CU(cudaGetFuncBySymbol(&f, (void *) k_empty)); int zero = 0; void * args[] = { &zero };
    timed("launch, runtime API",  200, 15, s, [&]() { k_empty<<<1, 1, 0, s>>>(0); });
    timed("launch, driver API",   200, 15, s, [&]() { CU(cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, s, args, nullptr)); });
    for (int n : { 1, 30, 150, 1000 }) {
        built b = make_graph(n, 0), u = make_graph(n, 1); const std::string size = std::to_string(n) + " jobs"; const int rounds = n > 500 ? 9 : 25;
        timed("graph launch, runtime API, " + size, 4, rounds, s, [&]() { CU(cudaGraphLaunch(b.e, s)); });
        timed("graph launch, driver API, " + size,  4, rounds, s, [&]() { CU(cuGraphLaunch(b.e, s)); });
        int which = 0;
        const auto whole = [&](bool driver) { cudaGraph_t g = which++ % 2 ? b.g : u.g; if (driver) { CUgraphExecUpdateResultInfo i; CU(cuGraphExecUpdate(b.e, g, &i)); } else { cudaGraphExecUpdateResultInfo i; CU(cudaGraphExecUpdate(b.e, g, &i)); } };
        std::vector<double> v[4];
        for (int r = 0; r < rounds; ++r) { double t = now(); whole(false); v[0].push_back(now() - t); t = now(); whole(true); v[1].push_back(now() - t); t = now(); CU(cudaGraphLaunch(b.e, s)); v[2].push_back(now() - t); CU(cudaStreamSynchronize(s)); t = now(); CU(cudaGraphLaunch(b.e, s)); v[3].push_back(now() - t); CU(cudaStreamSynchronize(s)); }
        out("graph update, runtime API, " + size, median(v[0]), "us"); out("graph update, driver API, " + size, median(v[1]), "us");
        out("first launch after an update, " + size, median(v[2]), "us"); 
        std::vector<double> one, node; for (int r = 0; r < 25; ++r) { void * a[] = { &r }; cudaKernelNodeParams p = {}; p.func = (void *) k_empty; p.gridDim = dim3(1); p.blockDim = dim3(1); p.kernelParams = a; double t = now(); CU(cudaGraphExecKernelNodeSetParams(b.e, b.nodes[n/2], &p)); one.push_back(now() - t); t = now(); CU(cudaGraphLaunch(b.e, s)); node.push_back(now() - t); CU(cudaStreamSynchronize(s)); }
        out("graph update of one job, " + size, median(one), "us", "then the launch " + std::to_string(median(node)));
        CU(cudaGraphExecDestroy(b.e)); CU(cudaGraphExecDestroy(u.e)); CU(cudaGraphDestroy(b.g)); CU(cudaGraphDestroy(u.g));
    }
    // small calls on an idle stream
    cudaEvent_t ev; CU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); k_empty<<<1, 1, 0, s>>>(0); CU(cudaStreamSynchronize(s));
    const auto cost = [&](const char * name, const std::function<void()> & call) { std::vector<double> v; for (int r = 0; r < 15; ++r) { const double t = now(); for (int i = 0; i < 200; ++i) call(); v.push_back((now() - t)/200*1e3); } out(name, median(v), "ns"); };
    cost("wait for an idle stream, runtime API", [&]() { CU(cudaStreamSynchronize(s)); });
    cost("wait for an idle stream, driver API",  [&]() { CU(cuStreamSynchronize(s)); });
    cost("cudaStreamQuery", [&]() { cudaStreamQuery(s); }); cost("cuStreamQuery", [&]() { cuStreamQuery(s); });
    cost("cudaSetDevice", [&]() { cudaSetDevice(0); }); int d; cost("cudaGetDevice", [&]() { cudaGetDevice(&d); });
    cudaPointerAttributes pa; cost("cudaPointerGetAttributes", [&]() { cudaPointerGetAttributes(&pa, &d); });
    cost("cudaEventRecord", [&]() { cudaEventRecord(ev, s); }); CU(cudaStreamSynchronize(s));
    void * p; cost("cudaMalloc + cudaFree of 4 KiB", [&]() { cudaMalloc(&p, 4096); cudaFree(p); });
}

// The GPU is done, the CPU sees it, looks at a number and starts the next job. That gap is what a step without the CPU can save
static void bench_gap() {
    cudaStream_t s; CU(cudaStreamCreate(&s)); int * flag; CU(cudaHostAlloc(&flag, 4096, cudaHostAllocMapped)); long long * stamp; CU(cudaHostAlloc(&stamp, 4096, 0)); (void) stamp;
    built big = make_graph(150, 0);
    cudaDeviceProp prop; CU(cudaGetDeviceProperties(&prop, 0)); const long long ticks = 200ll*prop.clockRate/1000; // 200 us at the base clock
    cudaEvent_t a, b, ev; CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b)); CU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    for (int how = 0; how < 5; ++how) for (int graph = 0; graph < 2; ++graph) {
        std::vector<double> v;
        for (int r = 0; r < 60; ++r) {
            *(volatile int *) flag = 0;
            k_spin<<<1, 1, 0, s>>>(ticks);
            if (how == 3) k_flag<<<1, 1, 0, s>>>(flag, 1);
            CU(cudaEventRecord(a, s));
            if (how == 0) CU(cudaStreamSynchronize(s));
            else if (how == 1) CU(cuStreamSynchronize(s));
            else if (how == 2) CU(cudaEventSynchronize(a));
            else if (how == 3) { const double t = now(); while (*(volatile int *) flag == 0 && now() - t < 1e5) {} } // never hangs
            // how == 4: the next job is queued behind the first one, the GPU does not wait for the CPU
            CU(cudaEventRecord(b, s)); // the time stamp in front of the next job
            if (graph) CU(cudaGraphLaunch(big.e, s)); else k_empty<<<1, 1, 0, s>>>(0);
            CU(cudaStreamSynchronize(s)); float ms; CU(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms*1e3);
        }
        const char * names[] = { "cudaStreamSynchronize", "cuStreamSynchronize", "cudaEventSynchronize", "a flag in pinned memory", "no wait, already queued" };
        out(std::string("GPU gap, CPU waits with ") + names[how] + (graph ? ", then a graph" : ", then a job"), median(v), "us");
    }
}

static int start_up() {
    const double t0 = now(); CU(cuInit(0)); const double t1 = now(); CU(cudaSetDevice(0)); int n; CU(cudaGetDeviceCount(&n)); void * p; const double t2 = now(); CU(cudaMalloc(&p, 4096)); const double t3 = now();
    k_empty<<<1, 1>>>(0); CU(cudaDeviceSynchronize()); const double t4 = now(); k_empty<<<1, 1>>>(0); CU(cudaDeviceSynchronize()); const double t5 = now(); CU(cudaMalloc(&p, 20480*MiB)); const double t6 = now();
    out("start: cuInit", (t1 - t0)/1e3, "ms"); out("start: device", (t2 - t1)/1e3, "ms"); out("start: first cudaMalloc", (t3 - t2)/1e3, "ms"); out("start: first kernel", (t4 - t3)/1e3, "ms"); out("start: second kernel", (t5 - t4)/1e3, "ms"); out("start: cudaMalloc of 20 GiB", (t6 - t5)/1e3, "ms");
    return 0;
}

static int quick() {
    CU(cudaSetDevice(0)); k_empty<<<1, 1>>>(0); CU(cudaDeviceSynchronize());
    int bad = 0; const auto check = [&](const char * name, double v, const char * unit, double limit, bool at_least) { const bool ok = at_least ? v >= limit : v <= limit; bad += !ok; out(name, v, unit, std::string(ok ? "good, " : "BAD, ") + (at_least ? "at least " : "at most ") + std::to_string(limit).substr(0, 6)); };
    std::vector<double> pins; for (int i = 0; i < 3; ++i) pins.push_back(pin_once(ALLOC, 64*MiB).pin/64);
    void * dev, * pin; CU(cudaMalloc(&dev, 64*MiB)); CU(cudaHostAlloc(&pin, 64*MiB, 0)); copy_speed(pin, dev, 64*MiB, cudaMemcpyDeviceToHost);
    const double d2h = gbs(64*MiB, copy_speed(pin, dev, 64*MiB, cudaMemcpyDeviceToHost)), h2d = gbs(64*MiB, copy_speed(dev, pin, 64*MiB, cudaMemcpyHostToDevice)); CU(cudaFree(dev));
    check("read the memory of the GPU", read_speed(6), "GB/s", 1600, true); check("copy to the host", d2h, "GB/s", 20, true); check("copy to the GPU", h2d, "GB/s", 20, true); check("pin 64 MiB", pins[0], "ms/MiB", 0.3, false);
    return bad ? 3 : 0;
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    alarm(mode == "all" ? 170 : 30); // it ends in any case
    json = fopen("host-bench.jsonl", mode == "all" ? "w" : "a");
    if (mode == "start") return start_up();
    if (mode == "quick") return quick();
    const double t0 = now(); struct rlimit rl; getrlimit(RLIMIT_MEMLOCK, &rl); out("limit of locked memory", rl.rlim_cur == RLIM_INFINITY ? -1 : rl.rlim_cur/1024.0, "KiB", "-1: none. The driver does not look at it");
    CU(cudaSetDevice(0)); k_empty<<<1, 1>>>(0); CU(cudaDeviceSynchronize());
    out("read the memory of the GPU", read_speed(10), "GB/s");
    bench_pin(""); bench_stall(ALLOC, 64*MiB); bench_stall(REG_LARGE, 64*MiB); bench_stall(ALLOC, 8*MiB); bench_copy(); bench_calls(); bench_gap();
    { // the same beside a busy GPU: jobs of 100 us, one behind the other
        std::atomic<bool> stop { false }; cudaDeviceProp prop; CU(cudaGetDeviceProperties(&prop, 0));
        std::thread busy([&]() { cudaStream_t s; CU(cudaSetDevice(0)); CU(cudaStreamCreate(&s)); while (!stop) { for (int i = 0; i < 20; ++i) k_spin<<<170, 64, 0, s>>>(prop.clockRate/10); CU(cudaStreamSynchronize(s)); } });
        usleep(50000); bench_pin(", GPU busy"); stop = true; busy.join();
    }
    out("all of it took", (now() - t0)/1e6, "s");
    return 0;
}
