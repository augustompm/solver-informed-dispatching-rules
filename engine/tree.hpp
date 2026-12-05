// Expression trees of the dispatching rules: the six operators, size and depth, and the prefix text used
// in every file.
#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

struct Node;
using NodeP = std::shared_ptr<const Node>;

struct Node {
    std::string label;
    std::vector<NodeP> children;
    bool is_terminal() const { return children.empty(); }
};

inline NodeP node(std::string label, std::vector<NodeP> children = {}) {
    auto n = std::make_shared<Node>();
    n->label = std::move(label);
    n->children = std::move(children);
    return n;
}

inline const std::vector<std::string> FUNCTIONS = {"+", "-", "*", "/", "min", "max"};

inline double protected_div(double a, double b) {
    return std::fabs(b) < 1e-10 ? 1.0 : a / b;
}

inline int tree_size(const NodeP& n) {
    int s = 1;
    for (auto& c : n->children) s += tree_size(c);
    return s;
}

inline int tree_depth(const NodeP& n) {
    if (n->is_terminal()) return 0;
    int d = 0;
    for (auto& c : n->children) d = std::max(d, tree_depth(c));
    return 1 + d;
}

inline std::string to_prefix(const NodeP& n) {
    if (n->is_terminal()) return n->label;
    std::string out = "(" + n->label;
    for (auto& c : n->children) out += " " + to_prefix(c);
    return out + ")";
}

inline NodeP parse_at(const std::vector<std::string>& toks, size_t& pos) {
    const std::string& tok = toks[pos++];
    if (tok != "(") return node(tok);
    std::string symbol = toks[pos++];
    std::vector<NodeP> children;
    while (toks[pos] != ")") children.push_back(parse_at(toks, pos));
    pos++;
    return node(symbol, std::move(children));
}

inline NodeP parse_prefix(const std::string& s) {
    std::string t;
    for (char c : s) {
        if (c == '(') t += " ( ";
        else if (c == ')') t += " ) ";
        else t += c;
    }
    std::istringstream ss(t);
    std::vector<std::string> toks;
    std::string w;
    while (ss >> w) toks.push_back(w);
    size_t pos = 0;
    return parse_at(toks, pos);
}
