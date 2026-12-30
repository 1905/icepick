#pragma once

// a random qwen4exp model on the CPU with one linear attention, one full attention and one MTP layer

#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

static constexpr int N_EMBD = 256;
static constexpr int N_HC   = 4;
static constexpr int N_VOC  = 128;

static gguf_context_ptr model_meta() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * g = meta.get();
    const auto key = [](const char * k) { return std::string("qwen4exp.") + k; };
    const auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, key(k).c_str(), v); };
    const auto arr = [&](const char * k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(g, key(k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    };

    gguf_set_val_str(g, "general.architecture", "qwen4exp");
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    u32("vocab_size",                        N_VOC);
    u32("context_length",                    256);
    u32("embedding_length",                  N_EMBD);
    u32("block_count",                       3); // linear attention, full attention, MTP
    u32("nextn_predict_layers",              1);
    u32("feed_forward_length",               384);
    u32("expert_feed_forward_length",        384);
    u32("expert_shared_feed_forward_length", 192);
    u32("expert_count",                      4);
    u32("expert_used_count",                 2);
    u32("attention.head_count",              2);
    u32("attention.head_count_kv",           2);
    u32("attention.key_length",              128);
    u32("attention.value_length",            128);
    u32("attention.indexer.head_count",      4);
    u32("attention.indexer.key_length",      128);
    u32("attention.indexer.top_k",           8);
    u32("hyper_connection.count",            N_HC);
    u32("hyper_connection.low_rank",         8);
    u32("rope.dimension_count",              128);
    u32("ssm.inner_size",                    256);
    u32("ssm.conv_kernel",                   4);
    u32("ssm.state_size",                    128);
    u32("ssm.time_step_rank",                2);
    u32("ssm.group_count",                   2);
    arr("attention.recurrent_layers",        { 1, 0, 0 });
    arr("attention.compress_ratios",         { 0, 4, 4 });
    arr("rope.dimension_sections",           { 32, 16, 16, 0 });
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    return meta;
}

static void set_tensor_data(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    // the decay of the running memory is -exp(A_log). With a positive value the memory grows with each token until it is infinite
    const bool decay = std::string(t->name).find("ssm_a") != std::string::npos;
    for (float & v : data) {
        v = decay ? -0.1f*std::exp(dist(gen)) : dist(gen);
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr tiny_qwen4exp_model() {
    gguf_context_ptr meta = model_meta();

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices  = cpu;
    mp.load_mtp = true;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
}
