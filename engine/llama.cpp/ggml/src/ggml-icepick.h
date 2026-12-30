#pragma once

#include <stdlib.h>
#include <string.h>

// whether name is in the comma separated list of the environment variable
// keep the result in a static const variable, the list does not change while the program runs
static inline bool icepick_listed(const char * variable, const char * name) {
    const size_t n = strlen(name);
    for (const char * p = getenv(variable); p != nullptr; p = strchr(p, ',')) {
        p += *p == ',';
        if (strncmp(p, name, n) == 0 && (p[n] == ',' || p[n] == '\0')) {
            return true;
        }
    }
    return false;
}

// gains that keep the text, on unless ICEPICK_OFF lists them
static inline bool icepick_off(const char * name) {
    return icepick_listed("ICEPICK_OFF", name);
}

// changes that can change the text or that need a measurement first, off unless ICEPICK_ON lists them
static inline bool icepick_on(const char * name) {
    return icepick_listed("ICEPICK_ON", name);
}
