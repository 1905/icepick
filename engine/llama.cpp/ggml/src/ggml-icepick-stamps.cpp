#include "ggml-icepick-stamps.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

int icepick_stamps_mode = getenv("ICEPICK_STAMPS") ? atoi(getenv("ICEPICK_STAMPS")) : 0;

namespace {

struct stamp {
    const char *    name;
    int64_t         t_us;
    int64_t         a;
    const void *    b;
    std::thread::id thread;
};

// a long answer has many more, only the first ones matter
constexpr size_t N_MAX = 2000;

std::mutex                   mutex;
std::vector<stamp>           stamps;
std::vector<const void *>    pointers;
std::vector<std::thread::id> threads;
int64_t                      t_begin = 0;

template <typename T>
size_t index_of(std::vector<T> & list, const T & x) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] == x) {
            return i;
        }
    }
    list.push_back(x);
    return list.size() - 1;
}

} // namespace

void icepick_stamp_add(const char * name, int64_t a, const void * b) {
    const int64_t t_us = ggml_time_us();
    std::lock_guard<std::mutex> lock(mutex);
    if (t_begin != 0 && stamps.size() < N_MAX) {
        stamps.push_back({ name, t_us, a, b, std::this_thread::get_id() });
    }
}

void icepick_stamp_begin(int64_t t_us) {
    std::lock_guard<std::mutex> lock(mutex);
    stamps.clear();
    stamps.reserve(N_MAX);
    t_begin = t_us;
}

void icepick_stamp_print(int64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    if (t_begin == 0) {
        return;
    }
    // [name, microseconds, a, number of b, thread]
    std::string line = "ICEPICK_STAMPS {\"id\":" + std::to_string(id) + ",\"stamps\":[";
    for (size_t i = 0; i < stamps.size(); ++i) {
        const auto & s = stamps[i];
        line += std::string(i ? "," : "") + "[\"" + s.name + "\"," + std::to_string(s.t_us - t_begin) + "," + std::to_string(s.a) + "," +
            std::to_string(s.b ? (int) index_of(pointers, s.b) : -1) + "," + std::to_string(index_of(threads, s.thread)) + "]";
    }
    line += "]}\n";
    fputs(line.c_str(), stderr);
    t_begin = 0;
}
