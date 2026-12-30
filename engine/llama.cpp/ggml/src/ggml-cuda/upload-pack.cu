#include "upload-pack.cuh"
#include "upload-pack.h"
#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include "../ggml-icepick.h"

#include <algorithm>
#include <cstring>

// __grid_constant__: the threads read the parameters in place, without a copy for each thread
// ref: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
static __global__ void upload_pack_inline(const __grid_constant__ ggml_upload_pack_inline args) {
    ggml_upload_pack_copy(args.list, args.words, blockIdx.x*blockDim.x + threadIdx.x, gridDim.x*blockDim.x);
}

static __global__ void upload_pack_scatter(const uint32_t * words, const __grid_constant__ ggml_upload_pack_list list) {
    ggml_upload_pack_copy(list, words, blockIdx.x*blockDim.x + threadIdx.x, gridDim.x*blockDim.x);
}

struct ggml_cuda_upload_ring {
    // more slots than batches that wait in the queue at one time, so that the host never waits for one in practice
    static constexpr int    N_SLOTS = 16;
    static constexpr size_t SIZE    = 256*1024;

    char *      host = nullptr;
    char *      dev  = nullptr;
    cudaEvent_t done[N_SLOTS] = {}; // the job has read the slot
    bool        used[N_SLOTS] = {};
    int         next = 0;
};

void ggml_cuda_upload_ring_free(ggml_cuda_upload_ring * ring) {
    if (ring == nullptr) {
        return;
    }
    for (cudaEvent_t ev : ring->done) {
        if (ev != nullptr) {
            CUDA_CHECK(cudaEventDestroy(ev));
        }
    }
    if (ring->dev != nullptr) {
        CUDA_CHECK(cudaFree(ring->dev));
    }
    if (ring->host != nullptr) {
        CUDA_CHECK(cudaFreeHost(ring->host));
    }
    delete ring;
}

static bool ggml_cuda_upload_ring_init(ggml_backend_cuda_context * ctx) {
    if (ctx->upload_ring != nullptr) {
        return ctx->upload_ring->dev != nullptr;
    }
    auto * ring = new ggml_cuda_upload_ring;
    ctx->upload_ring = ring;

    const size_t size = ggml_cuda_upload_ring::N_SLOTS*ggml_cuda_upload_ring::SIZE;
    if (cudaMallocHost((void **) &ring->host, size) != cudaSuccess) {
        ring->host = nullptr;
        return false;
    }
    if (cudaMalloc((void **) &ring->dev, size) != cudaSuccess) {
        ring->dev = nullptr;
        return false;
    }
    for (cudaEvent_t & ev : ring->done) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    return true;
}

bool ggml_cuda_set_tensors_packed(ggml_backend_t backend, ggml_tensor * const * tensors, const void * const * data, int n_tensors) {
    static const bool off = icepick_off("one-upload");

    if (off || n_tensors <= 0 || n_tensors > GGML_UPLOAD_PACK_MAX_ITEMS) {
        return false;
    }

    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_upload_pack_inline args; // only the used words are written
    memset(&args.list, 0, sizeof(args.list));

    size_t n_words = 0;
    for (int i = 0; i < n_tensors; ++i) {
        const size_t size = ggml_nbytes(tensors[i]);
        if (size == 0 || size % sizeof(uint32_t) != 0 || (uintptr_t) tensors[i]->data % sizeof(uint32_t) != 0 || !ggml_is_contiguous(tensors[i])) {
            return false;
        }
        args.list.items[i] = { (uint32_t *) tensors[i]->data, (uint32_t) n_words, (uint32_t) (size/sizeof(uint32_t)) };
        n_words += size/sizeof(uint32_t);
        if (n_words*sizeof(uint32_t) > ggml_cuda_upload_ring::SIZE) {
            return false;
        }
    }
    args.list.n_words = (uint32_t) n_words;
    args.list.n_items = (uint32_t) n_tensors;

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    const auto pack = [&](uint32_t * words) {
        for (int i = 0; i < n_tensors; ++i) {
            memcpy(words + args.list.items[i].begin, data[i], args.list.items[i].n*sizeof(uint32_t));
        }
    };

    if (n_words <= GGML_UPLOAD_PACK_INLINE_WORDS) {
        // the runtime copies the parameters, so the data needs no memory of its own and no copy job
        pack(args.words);
        upload_pack_inline<<<1, 256, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        ctx->n_uploads_packed++;
        return true;
    }

    if (!ggml_cuda_upload_ring_init(ctx)) {
        return false;
    }
    ggml_cuda_upload_ring & ring = *ctx->upload_ring;

    const int slot = ring.next;
    ring.next = (ring.next + 1) % ggml_cuda_upload_ring::N_SLOTS;
    if (ring.used[slot]) {
        CUDA_CHECK(cudaEventSynchronize(ring.done[slot]));
    }

    char * host = ring.host + slot*ggml_cuda_upload_ring::SIZE;
    char * dev  = ring.dev  + slot*ggml_cuda_upload_ring::SIZE;
    pack((uint32_t *) host);

    // a few words for each thread: up to 64 blocks of 256 threads
    const uint32_t n_blocks = std::min<uint32_t>(64, (uint32_t) (n_words + 511)/512);

    CUDA_CHECK(cudaMemcpyAsync(dev, host, n_words*sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    upload_pack_scatter<<<n_blocks, 256, 0, stream>>>((const uint32_t *) dev, args.list);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ring.done[slot], stream));
    ring.used[slot] = true;
    ctx->n_uploads_packed++;
    return true;
}
