// Terminal names and their slots (the eleven of NS-GP, three state terminals, then the registered cells),
// and the compilation of a tree into the postfix program the simulators run.
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "cells.hpp"
#include "tree.hpp"

static_assert(N_TERMS <= 64, "a terminal mask is one 64-bit word");

inline constexpr int MAX_N = 512;
inline constexpr int MAX_STACK = 32;

inline const std::vector<std::string> BASE_TERMS = {"SCORE", "DUR", "TO", "TC", "TA", "TR", "TSV", "TFV", "SL",
                                                    "RemT", "NS"};
inline const std::vector<std::string> STATE_TERMS = {"s.sat", "s.vfr", "s.nfe"};

HD inline bool has(uint64_t mask, int k) { return (mask >> k) & 1ull; }

inline int term_index(const std::string& label) {
    for (size_t j = 0; j < BASE_TERMS.size(); j++)
        if (BASE_TERMS[j] == label) return (int)j;
    for (size_t j = 0; j < STATE_TERMS.size(); j++)
        if (STATE_TERMS[j] == label) return (int)(BASE_TERMS.size() + j);
    return cell_slot(label);
}

inline uint64_t term_mask(const std::vector<std::string>& terms) {
    uint64_t m = 0;
    for (auto& t : terms) {
        int k = term_index(t);
        if (k < 0) throw std::runtime_error("unknown terminal " + t);
        m |= 1ull << k;
    }
    return m;
}

struct Compiled {
    std::vector<int32_t> ops;
    std::vector<std::array<int32_t, 2>> args;
};

inline int op_code(const std::string& label) {
    for (size_t j = 0; j < FUNCTIONS.size(); j++)
        if (FUNCTIONS[j] == label) return (int)j;
    throw std::runtime_error("unknown operator " + label);
}

inline void compile_into(const NodeP& nd, Compiled& out) {
    if (nd->is_terminal()) {
        int k = term_index(nd->label);
        if (k < 0) throw std::runtime_error("unknown terminal " + nd->label);
        out.ops.push_back(-1);
        out.args.push_back({k, 0});
        return;
    }
    compile_into(nd->children[0], out);
    int32_t left = (int32_t)out.ops.size() - 1;
    compile_into(nd->children[1], out);
    int32_t right = (int32_t)out.ops.size() - 1;
    out.ops.push_back(op_code(nd->label));
    out.args.push_back({left, right});
}

inline Compiled compile(const NodeP& tree) {
    Compiled c;
    compile_into(tree, c);
    return c;
}
