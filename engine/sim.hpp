// Processor simulation of a dispatching rule: the vehicles leave one after the other and each serves, at every
// decision, the feasible customer of highest priority; durations are drawn per scenario.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include "cells.hpp"
#include "instance.hpp"
#include "rng.hpp"
#include "vocab.hpp"

struct SimData {
    int n = 0, m = 3, ld = 0;
    double tmax = 0.0;
    std::vector<double> scores, durations, open_t, close_t, dist, dist_to_depot;

    SimData() = default;
    SimData(const Instance& inst, int vehicles) : m(vehicles) {
        n = inst.n_customers();
        ld = n + 1;
        tmax = inst.tmax;
        scores.resize(n); durations.resize(n); open_t.resize(n); close_t.resize(n);
        for (int i = 0; i < n; i++) {
            const POI& p = inst.pois[i + 1];
            scores[i] = p.score; durations[i] = p.duration;
            open_t[i] = p.open_time; close_t[i] = p.close_time;
        }
        std::vector<double> cx(ld), cy(ld);
        cx[0] = inst.depot().x; cy[0] = inst.depot().y;
        for (int i = 0; i < n; i++) { cx[i + 1] = inst.pois[i + 1].x; cy[i + 1] = inst.pois[i + 1].y; }
        dist.resize((size_t)ld * ld);
        for (int a = 0; a < ld; a++)
            for (int b = 0; b < ld; b++) {
                double dx = cx[a] - cx[b], dy = cy[a] - cy[b];
                dist[(size_t)a * ld + b] = std::sqrt(dx * dx + dy * dy);
            }
        dist_to_depot.resize(n);
        for (int i = 0; i < n; i++) dist_to_depot[i] = dist[(size_t)(i + 1) * ld + 0];
    }
};

inline double sample_duration(double expected, Mt19937& rng) {
    if (expected <= 0.0) return 0.0;
    double v = rng.gauss(expected, SIGMA * expected);
    return v > 0.0 ? v : 0.0;
}

inline std::vector<double> scenarios(const SimData& sd, int count, long long seed) {
    std::vector<double> out((size_t)count * sd.n);
    for (int s = 0; s < count; s++) {
        Mt19937 rng((uint64_t)(seed + s));
        for (int i = 0; i < sd.n; i++) out[(size_t)s * sd.n + i] = sample_duration(sd.durations[i], rng);
    }
    return out;
}

inline double ns(int i, double fin, const SimData& sd, const bool* visited) {
    const int ld = sd.ld, p = i + 1;
    double total = 0.0;
    for (int j = 0; j < sd.n; j++) {
        if (j == i || visited[j]) continue;
        double d = sd.dist[p * ld + j + 1];
        if (d < 1e-10) continue;
        double arrival = fin + d;
        if (arrival > sd.close_t[j]) continue;
        double start = arrival > sd.open_t[j] ? arrival : sd.open_t[j];
        if (start + sd.durations[j] + sd.dist_to_depot[j] > sd.tmax) continue;
        total += sd.scores[j] / d;
    }
    return total;
}

inline double eval(const int32_t* ops, const int32_t* args, int len, const double* terms, double* stack) {
    int sp = 0;
    for (int k = 0; k < len; k++) {
        int o = ops[k];
        if (o == -1) {
            stack[sp++] = terms[args[2 * k]];
            continue;
        }
        double b = stack[sp - 1];
        double a = stack[sp - 2];
        sp -= 2;
        if (o == 0) stack[sp] = a + b;
        else if (o == 1) stack[sp] = a - b;
        else if (o == 2) stack[sp] = XMUL(a, b);
        else if (o == 3) stack[sp] = fabs(b) < 1e-10 ? 1.0 : a / b;
        else if (o == 4) stack[sp] = a < b ? a : b;
        else stack[sp] = a > b ? a : b;
        sp++;
    }
    return stack[0];
}

struct State { double sat, vfrac, nfeas; };

inline State state(int cur, double t, const SimData& sd, const bool* visited, uint64_t mask) {
    State s{sd.tmax > 0.0 ? t / sd.tmax : 0.0, 0.0, 0.0};
    if (has(mask, 12) || has(mask, 13)) {
        double seen = 0.0;
        for (int j = 0; j < sd.n; j++) {
            if (visited[j]) { seen += 1.0; continue; }
            double arr = t + sd.dist[cur * sd.ld + j + 1];
            if (arr > sd.close_t[j]) continue;
            double st = arr > sd.open_t[j] ? arr : sd.open_t[j];
            if (st + sd.durations[j] + sd.dist_to_depot[j] > sd.tmax) continue;
            s.nfeas += 1.0;
        }
        s.vfrac = seen / sd.n;
    }
    return s;
}

inline void fill(int i, int cur, double t, int remaining, const SimData& sd, const bool* visited, uint64_t mask,
                 const State& st, double* terms, bool* scratch) {
    double ta = sd.dist[cur * sd.ld + i + 1];
    double to = sd.open_t[i] - t;
    double tc = sd.close_t[i] - t;
    double tsv = to > ta ? to : ta;
    double tfv = tsv + sd.durations[i];
    terms[0] = sd.scores[i];
    terms[1] = sd.durations[i];
    terms[2] = to;
    terms[3] = tc;
    terms[4] = ta;
    terms[5] = sd.dist_to_depot[i];
    terms[6] = tsv;
    terms[7] = tfv;
    terms[8] = tc - ta;
    terms[9] = XFMA((double)remaining, sd.tmax, (sd.tmax - t));
    double fin = t + tfv;
    terms[10] = has(mask, 10) ? ns(i, fin, sd, visited) : 0.0;
    terms[11] = has(mask, 11) ? st.sat : 0.0;
    terms[12] = has(mask, 12) ? st.vfrac : 0.0;
    terms[13] = has(mask, 13) ? st.nfeas : 0.0;
    const CellTable& ct = cells();
    Memo memo;
    for (int c = 0; c < MAX_CELLS; c++) memo.done[c] = 0;
    for (int c = 0; c < MAX_CELLS; c++)
        terms[N_FIXED + c] = (c < ct.n && has(mask, N_FIXED + c))
            ? cell_value(ct.c[c], i, fin, sd.scores.data(), sd.durations.data(), sd.open_t.data(), sd.close_t.data(),
                         sd.dist.data(), sd.ld, sd.dist_to_depot.data(), sd.tmax, visited, sd.n, scratch, memo)
            : 0.0;
}

inline bool feasible(int i, int cur, double t, const SimData& sd) {
    double arrival = t + sd.dist[cur * sd.ld + i + 1];
    if (arrival > sd.close_t[i]) return false;
    double start = arrival > sd.open_t[i] ? arrival : sd.open_t[i];
    return !(start + sd.durations[i] + sd.dist_to_depot[i] > sd.tmax);
}

inline int pick(int cur, double t, int remaining, const Compiled& c, const SimData& sd, const bool* visited,
                uint64_t mask, double* terms, double* stack, bool* scratch) {
    State st = state(cur, t, sd, visited, mask);
    int best = -1;
    double best_pri = -1e300;
    for (int i = 0; i < sd.n; i++) {
        if (visited[i] || !feasible(i, cur, t, sd)) continue;
        fill(i, cur, t, remaining, sd, visited, mask, st, terms, scratch);
        double pri = eval(c.ops.data(), &c.args[0][0], (int)c.ops.size(), terms, stack);
        if (pri != pri) pri = -1e300;
        if (pri > best_pri) { best_pri = pri; best = i; }
    }
    return best;
}

inline double simulate(const Compiled& c, const SimData& sd, const double* sampled, uint64_t mask, bool* visited,
                       double* terms, double* stack, bool* scratch) {
    for (int i = 0; i < sd.n; i++) visited[i] = false;
    double total = 0.0;
    for (int v = 0; v < sd.m; v++) {
        int remaining = sd.m - v - 1;
        int cur = 0;
        double t = 0.0;
        while (true) {
            int best = pick(cur, t, remaining, c, sd, visited, mask, terms, stack, scratch);
            if (best < 0) break;
            double arrival = t + sd.dist[cur * sd.ld + best + 1];
            double start = arrival > sd.open_t[best] ? arrival : sd.open_t[best];
            cur = best + 1;
            t = start + sampled[best];
            total += sd.scores[best];
            visited[best] = true;
        }
    }
    return total;
}

inline std::vector<double> simulate_all(const SimData& sd, const Compiled& c, const std::vector<double>& sampled,
                                        int count, uint64_t mask) {
    std::vector<char> visited(sd.n), scratch(sd.n);
    std::vector<double> terms(N_TERMS), stack(MAX_STACK), out(count);
    for (int s = 0; s < count; s++)
        out[s] = simulate(c, sd, &sampled[(size_t)s * sd.n], mask, (bool*)visited.data(), terms.data(), stack.data(),
                          (bool*)scratch.data());
    return out;
}
