// Genetic programming of NS-GP: ramped half-and-half initialisation, tournament selection, subtree crossover
// and mutation, and elitism, with the settings of the published baseline.
#pragma once
#include <algorithm>
#include <string>
#include <vector>
#include "rng.hpp"
#include "tree.hpp"

struct Gp {
    std::vector<std::string> terms;
    int population = 1024;
    int generations = 51;
    int min_depth = 2;
    int max_depth = 8;
    int tournament = 7;
    int elite = 10;
    double crossover = 0.80;
    double mutation = 0.15;
    int scenarios = 1;
};

inline NodeP leaf(const Gp& g, Mt19937& rng) {
    return node(g.terms[rng.choice_index(g.terms.size())]);
}

inline NodeP full(const Gp& g, Mt19937& rng, int depth) {
    if (depth <= 0) return leaf(g, rng);
    const std::string& symbol = FUNCTIONS[rng.choice_index(FUNCTIONS.size())];
    NodeP a = full(g, rng, depth - 1);
    NodeP b = full(g, rng, depth - 1);
    return node(symbol, {a, b});
}

inline NodeP grow(const Gp& g, Mt19937& rng, int depth) {
    if (depth <= 0) return leaf(g, rng);
    double nt = (double)g.terms.size();
    double nf = (double)FUNCTIONS.size();
    if (rng.random() < nt / (nt + nf)) return leaf(g, rng);
    const std::string& symbol = FUNCTIONS[rng.choice_index(FUNCTIONS.size())];
    NodeP a = grow(g, rng, depth - 1);
    NodeP b = grow(g, rng, depth - 1);
    return node(symbol, {a, b});
}

inline std::vector<NodeP> ramped(const Gp& g, Mt19937& rng) {
    std::vector<NodeP> pop;
    pop.reserve(g.population);
    int depths = g.max_depth - g.min_depth + 1;
    for (int i = 0; i < g.population; i++) {
        int d = g.min_depth + i % depths;
        if ((i / depths) % 2 == 0) pop.push_back(full(g, rng, d));
        else pop.push_back(grow(g, rng, d));
    }
    return pop;
}

inline void nodes_into(const NodeP& n, std::vector<const Node*>& out) {
    out.push_back(n.get());
    for (auto& c : n->children) nodes_into(c, out);
}

inline NodeP subtree_at(const NodeP& n, int index, int& counter) {
    if (++counter == index) return n;
    for (auto& c : n->children) {
        NodeP r = subtree_at(c, index, counter);
        if (r) return r;
    }
    return nullptr;
}

inline NodeP replace_at(const NodeP& n, int index, const NodeP& sub, int& counter) {
    if (++counter == index) return sub;
    if (n->is_terminal()) return n;
    std::vector<NodeP> children;
    children.reserve(n->children.size());
    for (auto& c : n->children) children.push_back(replace_at(c, index, sub, counter));
    return node(n->label, std::move(children));
}

inline NodeP subtree(const NodeP& root, int index) {
    int counter = -1;
    return subtree_at(root, index, counter);
}

inline NodeP replace(const NodeP& root, int index, const NodeP& sub) {
    int counter = -1;
    return replace_at(root, index, sub, counter);
}

inline int pick_point(const NodeP& tree, Mt19937& rng) {
    std::vector<const Node*> all;
    nodes_into(tree, all);
    std::vector<int> inner, leaves;
    for (int i = 0; i < (int)all.size(); i++) {
        if (all[i]->is_terminal()) leaves.push_back(i);
        else inner.push_back(i);
    }
    if (!inner.empty() && (leaves.empty() || rng.random() < 0.9)) return inner[rng.choice_index(inner.size())];
    return leaves[rng.choice_index(leaves.size())];
}

inline std::pair<NodeP, NodeP> crossover(const NodeP& p1, const NodeP& p2, Mt19937& rng, int max_depth) {
    int a = pick_point(p1, rng);
    int b = pick_point(p2, rng);
    NodeP s1 = subtree(p1, a);
    NodeP s2 = subtree(p2, b);
    NodeP c1 = replace(p1, a, s2);
    NodeP c2 = replace(p2, b, s1);
    if (tree_depth(c1) > max_depth) c1 = p1;
    if (tree_depth(c2) > max_depth) c2 = p2;
    return {c1, c2};
}

inline NodeP mutate(const NodeP& tree, const Gp& g, Mt19937& rng) {
    int a = pick_point(tree, rng);
    int depth = (int)rng.randint(g.min_depth, g.max_depth);
    NodeP m = replace(tree, a, grow(g, rng, depth));
    if (tree_depth(m) > g.max_depth) return tree;
    return m;
}

inline NodeP tournament(const std::vector<NodeP>& pop, const std::vector<double>& fit, int size, Mt19937& rng) {
    size_t k = std::min((size_t)size, pop.size());
    std::vector<size_t> pick = rng.sample(pop.size(), k);
    size_t best = pick[0];
    for (size_t j = 1; j < pick.size(); j++)
        if (fit[pick[j]] > fit[best]) best = pick[j];
    return pop[best];
}

inline std::vector<NodeP> step(const std::vector<NodeP>& pop, const std::vector<double>& fit, Mt19937& rng,
                               const Gp& g) {
    std::vector<int> order(pop.size());
    for (size_t i = 0; i < pop.size(); i++) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return fit[a] > fit[b]; });
    std::vector<NodeP> out;
    out.reserve(g.population);
    for (int e = 0; e < g.elite && e < (int)order.size(); e++) out.push_back(pop[order[e]]);
    while ((int)out.size() < g.population) {
        double r = rng.random();
        if (r < g.crossover) {
            NodeP p1 = tournament(pop, fit, g.tournament, rng);
            NodeP p2 = tournament(pop, fit, g.tournament, rng);
            auto [c1, c2] = crossover(p1, p2, rng, g.max_depth);
            out.push_back(c1);
            if ((int)out.size() < g.population) out.push_back(c2);
        } else if (r < g.crossover + g.mutation) {
            out.push_back(mutate(tournament(pop, fit, g.tournament, rng), g, rng));
        } else {
            out.push_back(tournament(pop, fit, g.tournament, rng));
        }
    }
    out.resize(g.population);
    return out;
}
