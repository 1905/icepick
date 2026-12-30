#pragma once
// The baseline: a Q8_0 product as ggml_cuda_mul_mat_q computes it without our kernels, with the width of a tile that it takes for n columns, and
// its second job. Needs emu.h, mmq.cuh, exact.h and data_mul_mat_q.

// as ggml_cuda_mmq_get_J_best in mmq.cu
static int best_width(const int n, const bool fallback) {
    int best = 0, tiles = INT_MAX;
    for (int J = 8; J <= 128 && tiles > 1; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, J, fallback, GGML_CUDA_CC_BLACKWELL, GGML_PREC_Q8);
        if (c.type != GGML_TYPE_COUNT && (n + c.J - 1)/c.J < tiles) {
            best = J; tiles = (n + c.J - 1)/c.J;
        }
    }
    return best;
}

// room behind the rows that ggml_cuda_mul_mat_q gives them, in blocks. mid-rows and the scratch of joined jobs have 128 + 8
static int room_of_old_way(const int J) { return (J*sizeof(block_q8_1_mmq) + 1023)/1024*1024/sizeof(block_q8_1_mmq); }

template <int J, bool fb>
static void old_way_J(const block_q8_0 * x, const block_q8_1_mmq * y, float * dst, const int rows, const int n, const int k, const int nsm) {
    constexpr ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, J, fb, GGML_CUDA_CC_BLACKWELL, GGML_PREC_Q8);
    if constexpr (c.type != GGML_TYPE_COUNT) {
        const int nb = k/32, ntj = (n + J - 1)/J, ntiles = (rows + c.I - 1)/c.I*ntj;
        // as launch_mul_mat_q_impl
        const int nblocks = 100*ntiles/(nsm*((ntiles + nsm - 1)/nsm)) >= 90 ? ntiles : std::min(nsm, ntiles*(k/256));
        exact<float> tmp((size_t) nblocks*c.J*c.I);
        const uint3 one = init_fastdiv_values(1);
        emu_shared = (char *) data_mul_mat_q;
        emu_launch({ (unsigned) nblocks, 1, 1 }, { 32, (unsigned) c.nthreads/32, 1 }, sizeof(data_mul_mat_q), [&]() {
            mul_mat_q<GGML_TYPE_Q8_0, J, fb, GGML_PREC_Q8, false>((const char *) x, nullptr, (const int *) y, nullptr, nullptr, dst, tmp.p, nullptr, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
                init_fastdiv_values(nb), rows, n, nb, n, rows, one, one, 0, 0, 0, one, one, 0, 0, 0, init_fastdiv_values(ntj), make_uint3(0, 0, 0), GGML_TYPE_F32);
        });
        if (ntiles % nblocks != 0) {
            emu_launch({ (unsigned) nblocks, (unsigned) c.I/32, 1 }, { 32, (unsigned) c.nthreads/64, 1 }, 64, [&]() {
                mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, J, fb, GGML_PREC_Q8, GGML_TYPE_F32>(
                    nullptr, nullptr, dst, tmp.p, init_fastdiv_values(nb), rows, n, rows, one, 0, one, 0, init_fastdiv_values(ntj), make_uint3(0, 0, 0));
            });
        }
    } else {
        printf("no tile of %d columns\n", J); exit(1);
    }
}

// J: best_width, or 128 as in the prompt blocks of 0.1
static void old_way(const block_q8_0 * x, const block_q8_1_mmq * y, float * dst, const int rows, const int n, const int k, const int nsm, const int J) {
    const auto run = [&](auto w) { constexpr int W = decltype(w)::value; rows % 128 != 0 ? old_way_J<W, true>(x, y, dst, rows, n, k, nsm) : old_way_J<W, false>(x, y, dst, rows, n, k, nsm); };
    switch (J) {
        case  32: run(std::integral_constant<int,  32>()); break;
        case  40: run(std::integral_constant<int,  40>()); break;
        case  48: run(std::integral_constant<int,  48>()); break;
        case  64: run(std::integral_constant<int,  64>()); break;
        case  80: run(std::integral_constant<int,  80>()); break;
        case  96: run(std::integral_constant<int,  96>()); break;
        case 112: run(std::integral_constant<int, 112>()); break;
        case 128: run(std::integral_constant<int, 128>()); break;
        default: printf("no case for tiles of %d columns\n", J); exit(1);
    }
}
