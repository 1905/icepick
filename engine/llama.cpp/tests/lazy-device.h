#pragma once

// A GPU without a GPU: a device with queues (streams), events and memory of its own, that computes with the CPU backend.
// Queued work runs as late as possible: only when the host waits for it, or some of it at every call when a seed is given.
// So work that is not ordered by a queue, an event or a wait reads or writes the wrong data in every run, not once in a while.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-icepick.h"
#include "../ggml/src/ggml-impl.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

// for a debugger or a preloaded library: called when the host waits for a graph
extern "C" __attribute__((weak)) void lazy_trace(void);

namespace lazy {

struct stream;

struct event {
    stream * last   = nullptr; // where it was recorded
    uint64_t ticket = 0;       // position in that stream
};

struct task {
    enum kind_t { UPLOAD, DOWNLOAD, COPY, GRAPH, WAIT } kind;
    std::function<void()> run;
    stream * wait_for = nullptr;
    uint64_t ticket   = 0;
};

struct stream {
    std::deque<task> tasks;
    uint64_t n_queued = 0;
    uint64_t n_done   = 0;
};

struct counters {
    int n_graphs        = 0;
    int n_graphs_forced = 0; // the host waited for a graph
    int max_graphs      = 0; // most graphs in the queues at one time
    int n_graphs_queued = 0;
    int n_packed        = 0; // uploads of several tensors in one task
    int n_downloads     = 0;
    int n_waits         = 0; // times that the host waited for one or more graphs
};

static size_t memory_free = 8ull << 30; // what the device reports
static std::atomic<size_t> memory_used { 0 };
static bool                memory_real = false; // report what is free without memory_used and memory_other
static std::atomic<size_t> memory_other { 0 };  // of another program

static std::atomic<int> n_pinned { 0 };      // allocations of pinned host memory
static std::atomic<int> slow_graph_ms { 0 }; // the next launch takes so long, once

static std::recursive_mutex mutex; // the thread of ckpt-card has a queue of its own
#define LAZY_LOCK std::lock_guard<std::recursive_mutex> lazy_lock(lazy::mutex)

static std::set<stream *> streams;
static counters           count;
static std::mt19937       rng;
static bool               random_order = false;

static bool runnable(const stream * s) {
    if (s->tasks.empty()) {
        return false;
    }
    const task & t = s->tasks.front();
    return t.kind != task::WAIT || t.wait_for == nullptr || t.wait_for->n_done >= t.ticket;
}

static void run_one(stream * s) {
    task t = std::move(s->tasks.front());
    s->tasks.pop_front();
    if (t.run) {
        t.run();
    }
    if (t.kind == task::GRAPH) {
        count.n_graphs++;
        count.n_graphs_queued--;
    }
    s->n_done++;
}

// run the stream up to the ticket, and what it waits for
static void run_until(stream * s, uint64_t ticket, bool host_waits) {
    while (s->n_done < ticket) {
        const task & t = s->tasks.front();
        if (t.kind == task::WAIT && t.wait_for != nullptr) {
            GGML_ASSERT(streams.count(t.wait_for) == 1);
            run_until(t.wait_for, t.ticket, host_waits);
        }
        if (host_waits && t.kind == task::GRAPH) {
            count.n_graphs_forced++;
            if (lazy_trace) {
                lazy_trace();
            }
        }
        run_one(s);
    }
}

// the host waits
static void host_wait(stream * s, uint64_t ticket) {
    LAZY_LOCK;
    const int n_forced = count.n_graphs_forced;
    run_until(s, ticket, true);
    count.n_waits += count.n_graphs_forced > n_forced;
}

static void maybe_run_some() {
    LAZY_LOCK;
    if (!random_order || streams.empty()) {
        return;
    }
    for (int n = rng() % 4; n > 0; --n) {
        auto it = streams.begin();
        std::advance(it, rng() % streams.size());
        if (runnable(*it)) {
            run_one(*it);
        }
    }
}

static void push(stream * s, task::kind_t kind, std::function<void()> run, stream * wait_for = nullptr, uint64_t ticket = 0) {
    LAZY_LOCK;
    task t;
    t.kind     = kind;
    t.run      = std::move(run);
    t.wait_for = wait_for;
    t.ticket   = ticket;
    s->tasks.push_back(std::move(t));
    s->n_queued++;
    count.n_downloads += kind == task::DOWNLOAD;
    if (kind == task::GRAPH) {
        count.max_graphs = std::max(count.max_graphs, ++count.n_graphs_queued);
    }
    maybe_run_some();
}

// ---- memory

static ggml_backend_buffer_type_t buffer_type();
static ggml_backend_buffer_type_t host_buffer_type();

static const ggml_backend_buffer_i buffer_i = {
    /*.free_buffer   =*/ [](ggml_backend_buffer_t b) {
        LAZY_LOCK;
        // nothing that is still queued may use it
        for (stream * s : streams) {
            for (const task & t : s->tasks) {
                if (t.kind != task::WAIT) {
                    fprintf(stderr, "a device buffer was freed while work was queued\n");
                    exit(1);
                }
            }
        }
        memory_used -= b->size;
        free(b->context);
    },
    /*.get_base      =*/ [](ggml_backend_buffer_t b) { return b->context; },
    /*.init_tensor   =*/ nullptr,
    /*.memset_tensor =*/ [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t o, size_t n) { memset((char *) t->data + o, v, n); },
    /*.set_tensor    =*/ [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t n) { maybe_run_some(); memcpy((char *) t->data + o, d, n); },
    /*.get_tensor    =*/ [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t n) { maybe_run_some(); memcpy(d, (const char *) t->data + o, n); },
    /*.set_tensor_2d =*/ nullptr,
    /*.get_tensor_2d =*/ nullptr,
    /*.cpy_tensor    =*/ nullptr,
    /*.clear         =*/ [](ggml_backend_buffer_t b, uint8_t v) { memset(b->context, v, b->size); },
    /*.reset         =*/ nullptr,
    /*.set_tensor_n  =*/ nullptr,
    /*.get_tensor_n  =*/ nullptr,
    /*.cpy_tensor_n  =*/ nullptr,
};

// ---- queue

struct backend_ctx {
    stream s;
    ggml_backend_ptr cpu;
};

static backend_ctx * ctx_of(ggml_backend_t b) { return (backend_ctx *) b->context; }

// the scheduler reuses the memory of the graph while it is still queued, as ggml-cuda has launched its kernels by then
struct graph_copy {
    std::vector<ggml_tensor> tensors;
    ggml_context_ptr ctx;
    ggml_cgraph * graph = nullptr;

    explicit graph_copy(const ggml_cgraph * g) {
        std::vector<const ggml_tensor *> all;
        std::unordered_map<const ggml_tensor *, size_t> at;
        const std::function<void(const ggml_tensor *)> add = [&](const ggml_tensor * t) {
            if (t == nullptr || !at.emplace(t, all.size()).second) {
                return;
            }
            all.push_back(t);
            add(t->view_src);
        };
        for (int i = 0; i < g->n_nodes; ++i) {
            add(g->nodes[i]);
            for (const ggml_tensor * src : g->nodes[i]->src) {
                add(src);
            }
        }
        const auto map = [&](const ggml_tensor * t) -> ggml_tensor * {
            return t ? &tensors[at.at(t)] : nullptr;
        };
        const size_t n = all.size();
        tensors.resize(n);
        for (size_t i = 0; i < n; ++i) {
            tensors[i] = *all[i];
        }
        for (int i = 0; i < g->n_nodes; ++i) {
            ggml_tensor * t = map(g->nodes[i]);
            for (ggml_tensor *& src : t->src) {
                src = map(src);
            }
        }
        for (size_t i = 0; i < n; ++i) {
            tensors[i].view_src = map(all[i]->view_src);
        }
        ctx.reset(ggml_init({ ggml_graph_overhead_custom(std::max(g->n_nodes, 1), false), nullptr, true }));
        graph = ggml_new_graph_custom(ctx.get(), std::max(g->n_nodes, 1), false);
        for (int i = 0; i < g->n_nodes; ++i) {
            graph->nodes[graph->n_nodes++] = map(g->nodes[i]);
        }
    }
};

static ggml_guid_t guid() {
    static ggml_guid g = { 0x1a, 0x2b, 0x3c, 0x4d, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    return &g;
}

static const ggml_backend_i backend_i = {
    /*.get_name            =*/ [](ggml_backend_t) { return "LAZY0"; },
    /*.free                =*/ [](ggml_backend_t b) {
        LAZY_LOCK;
        backend_ctx * c = ctx_of(b);
        run_until(&c->s, c->s.n_queued, false);
        streams.erase(&c->s);
        // a later wait for an event of this stream finds it done
        for (stream * s : streams) {
            for (task & t : s->tasks) {
                if (t.wait_for == &c->s) {
                    t.wait_for = nullptr;
                }
            }
        }
        delete c;
        delete b;
    },
    /*.set_tensor_async    =*/ [](ggml_backend_t b, ggml_tensor * t, const void * d, size_t o, size_t n) {
        char * dst = (char *) t->data + o;
        push(&ctx_of(b)->s, task::UPLOAD, [=]() { memcpy(dst, d, n); });
    },
    /*.get_tensor_async    =*/ [](ggml_backend_t b, const ggml_tensor * t, void * d, size_t o, size_t n) {
        const char * src = (const char *) t->data + o;
        push(&ctx_of(b)->s, task::DOWNLOAD, [=]() { memcpy(d, src, n); });
    },
    /*.set_tensor_2d_async =*/ nullptr,
    /*.get_tensor_2d_async =*/ nullptr,
    /*.cpy_tensor_async    =*/ [](ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * a, ggml_tensor * b) {
        if (src != dst || a->buffer == nullptr || a->buffer->buft != buffer_type()) {
            return false;
        }
        const void * from = a->data; void * to = b->data; const size_t n = ggml_nbytes(b);
        push(&ctx_of(dst)->s, task::COPY, [=]() { memmove(to, from, n); });
        return true;
    },
    /*.synchronize         =*/ [](ggml_backend_t b) { LAZY_LOCK; host_wait(&ctx_of(b)->s, ctx_of(b)->s.n_queued); },
    /*.graph_plan_create   =*/ nullptr,
    /*.graph_plan_free     =*/ nullptr,
    /*.graph_plan_update   =*/ nullptr,
    /*.graph_plan_compute  =*/ nullptr,
    /*.graph_compute       =*/ [](ggml_backend_t b, ggml_cgraph * g) {
        if (const int ms = slow_graph_ms.exchange(0)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
        auto copy = std::make_shared<graph_copy>(g);
        ggml_backend_t cpu = ctx_of(b)->cpu.get();
        push(&ctx_of(b)->s, task::GRAPH, [copy, cpu]() {
            if (ggml_backend_graph_compute(cpu, copy->graph) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "a graph failed\n");
                exit(1);
            }
        });
        return GGML_STATUS_SUCCESS;
    },
    /*.event_record        =*/ [](ggml_backend_t b, ggml_backend_event_t e) {
        LAZY_LOCK;
        event * ev = (event *) e->context;
        push(&ctx_of(b)->s, task::WAIT, nullptr); // a place in the queue
        ev->last   = &ctx_of(b)->s;
        ev->ticket = ctx_of(b)->s.n_queued;
    },
    /*.event_wait          =*/ [](ggml_backend_t b, ggml_backend_event_t e) {
        LAZY_LOCK;
        const event * ev = (const event *) e->context;
        push(&ctx_of(b)->s, task::WAIT, nullptr, streams.count(ev->last) ? ev->last : nullptr, ev->ticket);
    },
    /*.graph_optimize      =*/ nullptr,
};

// ---- device

static ggml_backend_dev_t cpu_dev() { return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }

extern ggml_backend_device device;

static const ggml_backend_device_i device_i = {
    /*.get_name             =*/ [](ggml_backend_dev_t) { return "LAZY0"; },
    /*.get_description      =*/ [](ggml_backend_dev_t) { return "CPU behind lazy queues"; },
    /*.get_memory           =*/ [](ggml_backend_dev_t, size_t * f, size_t * t) {
        const size_t used = memory_used + memory_other;
        *f = !memory_real ? memory_free : memory_free > used ? memory_free - used : 0;
        *t = 8ull << 30;
    },
    /*.get_type             =*/ [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; },
    /*.get_props            =*/ [](ggml_backend_dev_t, ggml_backend_dev_props * p) {
        *p = {};
        p->name = "LAZY0";
        p->description  = "CPU behind lazy queues";
        p->memory_free  = p->memory_total = 8ull << 30;
        p->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->caps.async   = true;
        p->caps.events  = true;
        p->caps.fast_async_host_input = true;
    },
    /*.init_backend         =*/ [](ggml_backend_dev_t, const char *) {
        backend_ctx * c = new backend_ctx;
        c->cpu.reset(ggml_backend_dev_init(cpu_dev(), nullptr));
        auto * set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev()), "ggml_backend_set_n_threads");
        if (set_n_threads) {
            set_n_threads(c->cpu.get(), 1);
        }
        LAZY_LOCK;
        streams.insert(&c->s);
        return new ggml_backend { guid(), backend_i, &device, c };
    },
    /*.get_buffer_type      =*/ [](ggml_backend_dev_t) { return buffer_type(); },
    /*.get_host_buffer_type =*/ [](ggml_backend_dev_t) { return host_buffer_type(); },
    /*.buffer_from_host_ptr =*/ nullptr,
    /*.supports_op          =*/ [](ggml_backend_dev_t, const ggml_tensor * op) { return ggml_backend_dev_supports_op(cpu_dev(), op); },
    /*.supports_buft        =*/ [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == buffer_type(); },
    /*.offload_op           =*/ nullptr,
    /*.event_new            =*/ [](ggml_backend_dev_t dev) { return new ggml_backend_event { dev, new event }; },
    /*.event_free           =*/ [](ggml_backend_dev_t, ggml_backend_event_t e) { delete (event *) e->context; delete e; },
    /*.event_synchronize    =*/ [](ggml_backend_dev_t, ggml_backend_event_t e) {
        LAZY_LOCK;
        const event * ev = (const event *) e->context;
        if (streams.count(ev->last)) {
            host_wait(ev->last, ev->ticket);
        }
    },
};

// like ggml_cuda_set_tensors_packed: one task, and the host memory is free at once
static bool set_tensors_packed(ggml_backend_t b, ggml_tensor * const * tensors, const void * const * data, int n) {
    static const bool off = icepick_off("one-upload");
    if (off) {
        return false;
    }
    auto copies = std::make_shared<std::vector<std::pair<void *, std::vector<char>>>>();
    for (int i = 0; i < n; ++i) {
        const char * d = (const char *) data[i];
        copies->emplace_back(tensors[i]->data, std::vector<char>(d, d + ggml_nbytes(tensors[i])));
    }
    push(&ctx_of(b)->s, task::UPLOAD, [copies]() {
        for (const auto & [dst, bytes] : *copies) {
            memcpy(dst, bytes.data(), bytes.size());
        }
    });
    count.n_packed++;
    return true;
}

static const ggml_backend_reg_i reg_i = {
    /*.get_name         =*/ [](ggml_backend_reg_t) { return "LAZY"; },
    /*.get_device_count =*/ [](ggml_backend_reg_t) -> size_t { return 1; },
    /*.get_device       =*/ [](ggml_backend_reg_t, size_t) { return &device; },
    /*.get_proc_address =*/ [](ggml_backend_reg_t, const char * name) -> void * {
        return strcmp(name, "ggml_backend_set_tensors_packed") == 0 ? (void *) set_tensors_packed : nullptr;
    },
};

static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, reg_i, nullptr };
ggml_backend_device device  = { device_i, &reg, nullptr };

static ggml_backend_buffer_type_t buffer_type() {
    static ggml_backend_buffer_type t = {
        {
            /*.get_name         =*/ [](ggml_backend_buffer_type_t) { return "LAZY0"; },
            /*.alloc_buffer     =*/ [](ggml_backend_buffer_type_t b, size_t n) -> ggml_backend_buffer_t {
                void * p = aligned_alloc(128, GGML_PAD(std::max<size_t>(n, 1), 128));
                memset(p, 0xA5, n);
                memory_used += n;
                return ggml_backend_buffer_init(b, buffer_i, p, n);
            },
            /*.alloc_buffer_n   =*/ nullptr,
            /*.get_alignment    =*/ [](ggml_backend_buffer_type_t) -> size_t { return 128; },
            /*.get_max_size     =*/ nullptr,
            /*.get_alloc_size   =*/ nullptr,
            /*.get_alloc_size_n =*/ nullptr,
            /*.is_host          =*/ nullptr,
        },
        &device, nullptr,
    };
    return &t;
}

// pinned memory: normal memory that is counted
static ggml_backend_buffer_type_t host_buffer_type() {
    static ggml_backend_buffer_type t = {
        {
            /*.get_name         =*/ [](ggml_backend_buffer_type_t) { return "LAZY_Host"; },
            /*.alloc_buffer     =*/ [](ggml_backend_buffer_type_t b, size_t n) -> ggml_backend_buffer_t {
                n_pinned++;
                ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(aligned_alloc(4096, GGML_PAD(std::max<size_t>(n, 1), 4096)), n);
                buf->buft = b;
                buf->iface.free_buffer = [](ggml_backend_buffer_t b) { free(b->context); };
                return buf;
            },
            /*.alloc_buffer_n   =*/ nullptr,
            /*.get_alignment    =*/ [](ggml_backend_buffer_type_t) -> size_t { return 128; },
            /*.get_max_size     =*/ nullptr,
            /*.get_alloc_size   =*/ nullptr,
            /*.get_alloc_size_n =*/ nullptr,
            /*.is_host          =*/ [](ggml_backend_buffer_type_t) { return true; },
        },
        &device, nullptr,
    };
    return &t;
}

} // namespace lazy
