#pragma once

// the choice between launching, capturing and replaying a ggml graph, without CUDA types so that it can be tested on the CPU

enum ggml_cuda_graph_mode {
    GGML_CUDA_GRAPH_DIRECT,  // launch each job alone
    GGML_CUDA_GRAPH_CAPTURE, // launch it chunk by chunk while it is captured
    GGML_CUDA_GRAPH_REPLAY,  // launch what was captured before
};

// warmup_complete: state of the graph, false at first
// properties_changed: the graph is not the one of the last call
// keep: see ggml_cgraph::keep. A capture takes about as long as launching each job alone, so it pays off if the graph comes back once
static inline ggml_cuda_graph_mode ggml_cuda_graph_next_mode(bool & warmup_complete, bool properties_changed, bool has_instances, bool keep) {
    if (properties_changed && !keep) {
        // launch it directly until it is stable
        warmup_complete = false;
        return GGML_CUDA_GRAPH_DIRECT;
    }

    // before the warmup is complete, the instances can belong to an older graph than the properties
    const bool capture = properties_changed || !warmup_complete || !has_instances;
    warmup_complete = true;

    return capture ? GGML_CUDA_GRAPH_CAPTURE : GGML_CUDA_GRAPH_REPLAY;
}
