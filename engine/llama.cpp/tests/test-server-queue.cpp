// server_queue::yield_to_queue: tasks that arrive while the main thread works are processed on another thread, declined ones come
// back in their order, no task is lost. And a yield without tasks costs no switch between threads (quiet-yield).

#include "server-queue.h"
#include "server-task.h"

#include "../ggml/src/ggml-icepick.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    server_queue queue;

    std::atomic<int>  n_early{0};    // metrics tasks processed during a yield
    std::atomic<int>  n_late{0};     // metrics tasks processed between the updates
    std::vector<int>  others;        // the ids of the other tasks, all processed on the main thread
    std::atomic<bool> in_work{false};
    std::atomic<int>  n_updates{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> measured{false}; // no other task arrives before
    std::atomic<int>  n_next{0};       // times that the worker was woken for the task of the next step
    double us_empty = 0;

    const auto main_thread = [&]() { return std::this_thread::get_id(); };
    std::thread::id id_main;

    queue.on_new_task([&](server_task && task, bool is_yielding) {
        if (is_yielding) {
            // the thread that computes is never used for this
            failed = failed || std::this_thread::get_id() == id_main;
            if (task.type != SERVER_TASK_TYPE_METRICS) {
                n_next += !measured && task.type == SERVER_TASK_TYPE_NEXT_RESPONSE;
                return false;
            }
            n_early++;
            return true;
        }
        if (task.type == SERVER_TASK_TYPE_METRICS) {
            n_late++;
        } else if (task.type != SERVER_TASK_TYPE_NEXT_RESPONSE) {
            others.push_back(task.id);
        }
        return true;
    });

    constexpr int n_posts = 3000;

    queue.on_update_slots([&]() {
        id_main = main_thread();
        n_updates++;
        if (us_empty == 0) {
            // an answer that nobody disturbs: only the task for the next step is there, as in the server
            server_task next(SERVER_TASK_TYPE_NEXT_RESPONSE);
            next.id = queue.get_new_id();
            queue.post(std::move(next));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5000; ++i) {
                queue.yield_to_queue([]() {});
            }
            us_empty = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/5000;
            measured = true;
        }
        for (int i = 0; i < 20; ++i) {
            queue.yield_to_queue([&]() {
                in_work = true;
                std::this_thread::sleep_for(std::chrono::microseconds(i % 4 == 0 ? 0 : 50*(i % 3)));
                in_work = false;
            });
        }
        // an exception of the work comes back, and the queue still works
        bool caught = false;
        try {
            queue.yield_to_queue([]() { throw std::runtime_error("work"); });
        } catch (const std::runtime_error &) {
            caught = true;
        }
        failed = failed || !caught;
    });

    std::vector<int> posted;
    bool answered = false;
    std::thread client([&]() {
        const auto post = [&](server_task_type type) {
            server_task task(type);
            task.id = queue.get_new_id();
            const int id = task.id;
            queue.post(std::move(task));
            return id;
        };
        while (!measured) {
            std::this_thread::yield();
        }
        for (int i = 0; i < n_posts; ++i) {
            if (i % 3 == 0) {
                posted.push_back(post(SERVER_TASK_TYPE_SLOT_ERASE));
            } else {
                post(SERVER_TASK_TYPE_METRICS);
            }
            if (i % 7 == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(i % 200));
            }
        }
        // a task that arrives while a long work runs is processed before that work ends
        for (int k = 0; k < 2000 && !answered; ++k) {
            while (!in_work) {
                std::this_thread::yield();
            }
            const int before = n_early;
            post(SERVER_TASK_TYPE_METRICS);
            while (in_work && n_early == before) {
                std::this_thread::yield();
            }
            answered = n_early > before;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        queue.terminate();
    });

    queue.start_loop();
    client.join();

    const bool all = n_early + n_late >= n_posts - (int) posted.size() && others == posted;
    printf("%d updates, %d metrics tasks during a yield, %d between, %zu of %zu other tasks in order, a yield without tasks takes %.2f us\n",
            n_updates.load(), n_early.load(), n_late.load(), others.size(), posted.size(), us_empty);

    bool ok = all && answered && n_early > 0 && !failed;
    printf("the worker was woken %d times for the task of the next step\n", n_next.load());
    if (!icepick_off("quiet-yield") && (us_empty > 5.0 || n_next > 0)) {
        printf("a yield without tasks waits for another thread\n");
        ok = false;
    }
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
