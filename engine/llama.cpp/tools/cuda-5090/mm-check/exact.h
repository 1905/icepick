#pragma once
// needs emu.h and, with the address sanitizer, sanitizer/asan_interface.h
template <typename T> struct exact { // a buffer of the exact size, the address sanitizer sees every step beside it
    T * p; size_t n;
    explicit exact(size_t n) : p((T *) aligned_alloc(128, (n*sizeof(T) + 127)/128*128)), n(n) {
#ifdef __SANITIZE_ADDRESS__
        const size_t end = (n*sizeof(T) + 7)/8*8, all = (n*sizeof(T) + 127)/128*128;
        if (all > end) __asan_poison_memory_region((char *) p + end, all - end);
#endif
    }
    ~exact() {
#ifdef __SANITIZE_ADDRESS__
        __asan_unpoison_memory_region(p, (n*sizeof(T) + 127)/128*128);
#endif
        free(p);
    }
};
