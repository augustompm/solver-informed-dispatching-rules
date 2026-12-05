// Doubles written and read as the sixteen hexadecimal digits of their bits, the form of the reference files
// produced by the Python implementation.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

inline std::string dhex(double x) {
    uint64_t u;
    std::memcpy(&u, &x, 8);
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)u);
    return buf;
}

inline double hexd(const std::string& h) {
    uint64_t u = std::stoull(h, nullptr, 16);
    double x;
    std::memcpy(&x, &u, 8);
    return x;
}
