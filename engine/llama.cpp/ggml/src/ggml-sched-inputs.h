#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// value = true: ggml_backend_sched_graph_compute_async returns while the last split may still read the graph inputs in host
// memory. Before writing them again, call ggml_backend_sched_synchronize_inputs. Everything that the scheduler itself does
// with this memory waits as needed. Applies to all schedulers that share the compute buffers.
GGML_API void ggml_backend_sched_set_async_inputs(ggml_backend_sched_t sched, bool value);

// value = true: the next graphs may be prepared and queued while the backend still computes the ones before them.
// - The inputs of the last split go to a second buffer on the device at once, on a stream of their own. The copy from there
//   to the graph is queued behind the running graph. Needs ggml_backend_sched_set_async_inputs.
// - A new allocation plan waits for the backends only if it replaces a compute buffer.
// All queued work that uses the compute buffers must be ordered on the backends of this scheduler, e.g. by an event that its
// stream waits for. Kept until the next call, for this scheduler only.
GGML_API void ggml_backend_sched_set_ahead(ggml_backend_sched_t sched, bool value);

// how often the inputs of a graph went through the second buffer, for tests and logs, all schedulers that share the buffers
GGML_API int64_t ggml_backend_sched_get_n_staged(ggml_backend_sched_t sched);

// wait until no queued copy reads the host compute buffers of this scheduler and of those that share them
GGML_API void ggml_backend_sched_synchronize_inputs(ggml_backend_sched_t sched);

// called before the allocator frees a compute buffer to replace it with a larger one: queued work may still use it
GGML_API void ggml_gallocr_set_free_callback(ggml_gallocr_t galloc, void (*callback)(void * user_data), void * user_data);

#ifdef __cplusplus
}
#endif
