#pragma once

// mul_mat_q splits k of some tiles between its blocks (stream-k): the block with the end of k writes its sum to dst, a second
// job adds the sums p of the parts before it: dst = end + ((p[n-1] + p[n-2]) + ... + p[0]).
// To get the same bits, a kernel that reads all of k in one block starts a new sum at the same places and adds in the same order.
// Everything here also compiles on the host.

#include <cstdint>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#define __device__
#define __forceinline__ inline
#endif
#endif

static constexpr int MMQ_RING_TILE        = 128; // rows and columns of a tile of mul_mat_q
static constexpr int MMQ_RING_STAGES_ITER = 2;   // stages per step of k (256 values) of mul_mat_q
static constexpr int MMQ_RING_MAX_SPLIT   = 512; // tiles, limited by the 4 KiB of kernel parameters
static constexpr int MMQ_RING_MAX_ITERS   = 32;  // steps of k, the bits of a mask

struct mmq_ring_split {
    int      ntj;     // columns of tiles of mul_mat_q
    bool     any;     // false: no tile is split and the masks are not set
    uint32_t mask[MMQ_RING_MAX_SPLIT]; // for each tile of mul_mat_q: bit s is set if a block of mul_mat_q starts at step s > 0
};

// false if the splits of mul_mat_q cannot be described
static inline bool mmq_ring_get_split(mmq_ring_split & split, const int64_t nrows_x, const int64_t ncols, const int64_t ncols_x, const int nsm) {
    const int64_t nti    = (nrows_x + MMQ_RING_TILE - 1)/MMQ_RING_TILE;
    const int64_t ntj    = (ncols   + MMQ_RING_TILE - 1)/MMQ_RING_TILE;
    const int64_t ntiles = nti*ntj;
    const int64_t niters = ncols_x/256;
    split.ntj = (int) ntj;
    split.any = false;

    // as in launch_mul_mat_q_impl
    const int64_t nwaves     = (ntiles + nsm - 1)/nsm;
    const int64_t efficiency = 100*ntiles/(nsm*nwaves);
    const int64_t nwork      = ntiles*niters;
    const int64_t nblocks    = efficiency >= 90 ? ntiles : (nsm < nwork ? nsm : nwork);
    if (nblocks == ntiles || niters == 1) {
        return true; // one block per tile, or a tile has one step
    }
    if (niters > MMQ_RING_MAX_ITERS || ntiles > MMQ_RING_MAX_SPLIT) {
        return false;
    }
    for (int64_t t = 0; t < ntiles; ++t) {
        split.mask[t] = 0;
    }
    const int64_t kb_tile = 8*niters; // blocks of 32 values
    for (int64_t b = 0; b < nblocks; ++b) {
        int64_t kbc = b*(ntiles*kb_tile)/nblocks;
        kbc -= (kbc % kb_tile) % 8;
        const int64_t s = (kbc % kb_tile)/8;
        if (s > 0) {
            split.mask[kbc/kb_tile] |= uint32_t(1) << s;
            split.any = true;
        }
    }
    return true;
}

enum mmq_ring_end {
    MMQ_RING_END_NONE,
    MMQ_RING_END_PART, // the last stage of a part, others of this tile follow
    MMQ_RING_END_TILE, // the last stage of the tile
};

static __host__ __device__ __forceinline__ int mmq_ring_highest_bit(const uint32_t x) {
#ifdef __CUDA_ARCH__
    return 31 - __clz(x);
#else
    return 31 - __builtin_clz(x);
#endif
}

// The order of the stages of a tile: the part before the last one, the one before that one, ..., the first one, the last one.
struct mmq_ring_cursor {
    int tile;
    int stage;
    int part_begin; // steps of k
    int part_end;
    int last_begin; // of the last part, 0: the tile is not split
    uint32_t parts; // bit s: a part starts at step s

    __host__ __device__ __forceinline__ bool is_split() const { return last_begin != 0; }

    __host__ __device__ __forceinline__ void part_before(const int end) {
        part_end   = end;
        part_begin = mmq_ring_highest_bit(parts & ((uint32_t(1) << end) - 1));
    }

    // I, J: the size of the tiles, both divide MMQ_RING_TILE
    __host__ __device__ __forceinline__ void start(const mmq_ring_split & split, const int t, const int ntj, const int nstages, const int I, const int J) {
        tile  = t;
        parts = 1;
        if (split.any) {
            const int tile_ref = ((t / ntj)*I/MMQ_RING_TILE)*split.ntj + (t % ntj)*J/MMQ_RING_TILE;
            // the loads of the next tile may be asked for behind the last one, they are not made
            parts |= tile_ref < MMQ_RING_MAX_SPLIT ? split.mask[tile_ref] : 0;
        }
        last_begin = mmq_ring_highest_bit(parts);
        if (last_begin == 0) {
            part_begin = 0;
            part_end   = nstages/MMQ_RING_STAGES_ITER;
        } else {
            part_before(last_begin);
        }
        stage = part_begin*MMQ_RING_STAGES_ITER;
    }

    // go to the next stage, returns what the current one is
    __host__ __device__ __forceinline__ mmq_ring_end advance(const mmq_ring_split & split, const int ntj, const int nstages, const int I, const int J) {
        if (++stage < part_end*MMQ_RING_STAGES_ITER) {
            return MMQ_RING_END_NONE;
        }
        if (part_end*MMQ_RING_STAGES_ITER == nstages) {
            start(split, tile + 1, ntj, nstages, I, J);
            return MMQ_RING_END_TILE;
        }
        if (part_begin == 0) {
            part_begin = last_begin;
            part_end   = nstages/MMQ_RING_STAGES_ITER;
        } else {
            part_before(part_begin);
        }
        stage = part_begin*MMQ_RING_STAGES_ITER;
        return MMQ_RING_END_PART;
    }
};
