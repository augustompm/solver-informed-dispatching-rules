// Grammar cells: a greedy walk of k steps from each candidate under one of nineteen policies, read as prize,
// count, time, slack, feasible customers or risk of a missed window; parsing, registry and processor value.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "common.hpp"

inline constexpr int N_FIXED = 14;
inline constexpr int MAX_CELLS = 30;
inline constexpr int N_TERMS = N_FIXED + MAX_CELLS;
inline constexpr int KMAX = 5;
inline constexpr double SIGMA = 0.2;
inline constexpr double EPS = 1e-10;
inline constexpr double SQRT2 = 1.4142135623730951;

enum Stat : int8_t { PRZ, CNT, TIM, SLK, FEAS, MAW, PAW, DSP };

enum Pol : int8_t { RP_TX, RP_SCORE_HI, RP_SCORE_LO, RP_DUR_HI, RP_DUR_LO, RP_TO_HI, RP_TO_LO, RP_TC_HI, RP_TC_LO,
                    RP_TA_HI, RP_TA_LO, RP_TR_HI, RP_TR_LO, RP_TSV_HI, RP_TSV_LO, RP_TFV_HI, RP_TFV_LO, RP_SL_HI,
                    RP_SL_LO, N_POL };

inline const char* const POL_NAMES[N_POL] = {"tx", "scorehi", "scorelo", "durhi", "durlo", "tohi", "tolo", "tchi",
                                             "tclo", "tahi", "talo", "trhi", "trlo", "tsvhi", "tsvlo", "tfvhi",
                                             "tfvlo", "slhi", "sllo"};

struct Cell { int8_t k, stat, stress, pol, slot; };
struct CellTable { int n; Cell c[MAX_CELLS]; int8_t feas[MAX_CELLS]; };

inline bool parse_cell(const std::string& label, Cell& out) {
    if (label == "R.K0.feas") { out = Cell{0, FEAS, 0, 0, 0}; return true; }
    if (label == "R.K0.s.feas") { out = Cell{0, FEAS, 1, 0, 0}; return true; }
    size_t dot = label.find('.');
    if (dot == std::string::npos || dot < 3 || label[0] != 'R') return false;
    std::string pol = label.substr(1, dot - 1), rest = label.substr(dot + 1);
    int p = -1;
    for (int q = 0; q < N_POL; q++) if (pol == POL_NAMES[q]) p = q;
    if (p < 0 || rest.size() < 5 || rest[0] != 'K' || rest[2] != '.') return false;
    int k = rest[1] - '0';
    if (!(k == 1 || k == 2 || k == 3 || k == 5)) return false;
    std::string tail = rest.substr(3);
    bool stress = tail.size() > 2 && tail.compare(0, 2, "s.") == 0;
    if (stress) tail = tail.substr(2);
    int st = tail == "prz" ? PRZ : tail == "cnt" ? CNT : tail == "tim" ? TIM : tail == "slk" ? SLK
           : tail == "feas" ? FEAS : tail == "maw" ? MAW : tail == "paw" ? PAW : tail == "dsp" ? DSP : -1;
    if (st < 0 || (st >= MAW && stress)) return false;
    out = Cell{(int8_t)k, (int8_t)st, (int8_t)stress, (int8_t)p, 0};
    return true;
}

struct CellRegistry {
    std::vector<std::string> labels;
    CellTable table{0, {}, {}};
};

inline CellRegistry& registry() {
    static CellRegistry r;
    return r;
}

inline int cell_slot(const std::string& label) {
    Cell cs;
    if (!parse_cell(label, cs)) return -1;
    CellRegistry& r = registry();
    for (size_t j = 0; j < r.labels.size(); j++)
        if (r.labels[j] == label) return N_FIXED + (int)j;
    if ((int)r.labels.size() >= MAX_CELLS) throw std::runtime_error("more than MAX_CELLS cells, last: " + label);
    if (cs.k > 0) {
        int slot = -1, used = 0;
        for (int j = 0; j < r.table.n; j++) {
            const Cell& o = r.table.c[j];
            if (o.k == 0) continue;
            if (o.slot + 1 > used) used = o.slot + 1;
            if (o.pol == cs.pol && o.stress == cs.stress) slot = o.slot;
        }
        cs.slot = (int8_t)(slot >= 0 ? slot : used);
        if (cs.stat == FEAS) r.table.feas[cs.slot] = 1;
    }
    r.labels.push_back(label);
    r.table.c[r.table.n++] = cs;
    return N_FIXED + (int)r.labels.size() - 1;
}

#ifdef __CUDACC__
__constant__ CellTable cell_table_dev;
#endif

HD inline const CellTable& cells() {
#if defined(__CUDA_ARCH__)
    return cell_table_dev;
#else
    return registry().table;
#endif
}

HD inline double roll_value(int pol, int q, double t, double d, const double* scores, const double* durations,
                            const double* open_t, const double* close_t, const double* dist_to_depot) {
    if (pol == RP_TX) return scores[q] / (d > EPS ? d : EPS);
    double to = open_t[q] - t;
    double tsv = to > d ? to : d;
    double x;
    switch (pol) {
        case RP_SCORE_HI: case RP_SCORE_LO: x = scores[q]; break;
        case RP_DUR_HI: case RP_DUR_LO: x = durations[q]; break;
        case RP_TO_HI: case RP_TO_LO: x = to; break;
        case RP_TC_HI: case RP_TC_LO: x = close_t[q] - t; break;
        case RP_TA_HI: case RP_TA_LO: x = d; break;
        case RP_TR_HI: case RP_TR_LO: x = dist_to_depot[q]; break;
        case RP_TSV_HI: case RP_TSV_LO: x = tsv; break;
        case RP_TFV_HI: case RP_TFV_LO: x = tsv + durations[q]; break;
        default: x = (close_t[q] - t) - d; break;
    }
    return (pol % 2 == 1) ? x : -x;
}

struct Memo {
    int done[MAX_CELLS];
    double prz[MAX_CELLS][KMAX + 1], cnt[MAX_CELLS][KMAX + 1], tim[MAX_CELLS][KMAX + 1], slk[MAX_CELLS][KMAX + 1];
    double feas[MAX_CELLS][KMAX + 1], maw[MAX_CELLS][KMAX + 1], paw[MAX_CELLS][KMAX + 1], dsp[MAX_CELLS][KMAX + 1];
};

inline double cell_value(const Cell& cs, int i, double fin, const double* scores, const double* durations,
                         const double* open_t, const double* close_t, const double* dist, int ld,
                         const double* dist_to_depot, double tmax, const bool* visited, int n, bool* scratch,
                         Memo& m) {
    bool stress = cs.stress != 0;
    if (cs.k == 0) {
        double t0 = stress ? XFMA(SIGMA, durations[i], fin) : fin;
        int cur0 = i + 1;
        double nf0 = 0.0;
        for (int q = 0; q < n; q++) {
            if (q == i || visited[q]) continue;
            double d = dist[cur0 * ld + q + 1];
            if (stress && d < EPS) continue;
            double arr = t0 + d;
            if (arr > close_t[q]) continue;
            double start = arr > open_t[q] ? arr : open_t[q];
            double dur_q = stress ? XMUL(durations[q], (1.0 + SIGMA)) : durations[q];
            if (XADD(XADD(start, dur_q), dist_to_depot[q]) > tmax) continue;
            nf0 += 1.0;
        }
        return nf0;
    }
    const int s = cs.slot;
    if (!m.done[s]) {
        const bool need_feas = cells().feas[s] != 0;
        for (int j = 0; j < n; j++) scratch[j] = visited[j];
        scratch[i] = true;
        double t = stress ? XFMA(SIGMA, durations[i], fin) : fin;
        int cur = i + 1;
        double prz = 0.0, cnt = 0.0, slk = 0.0;
        m.prz[s][0] = 0.0; m.cnt[s][0] = 0.0; m.tim[s][0] = t - fin; m.slk[s][0] = 0.0;
        m.feas[s][KMAX] = 0.0;
        double sd0 = XMUL(SIGMA, durations[i]);
        double rv = XMUL(sd0, sd0);
        double pok = 1.0, paw = 0.0;
        m.maw[s][0] = 0.0; m.paw[s][0] = 0.0; m.dsp[s][0] = sqrt(rv);
        int step = 0;
        for (;; step++) {
            if (step == KMAX && !need_feas) break;
            int best = -1;
            double best_v = 0.0, nf = 0.0;
            for (int q = 0; q < n; q++) {
                if (scratch[q]) continue;
                double d = dist[cur * ld + q + 1];
                if (stress && d < EPS) continue;
                double arr = t + d;
                if (arr > close_t[q]) continue;
                double start = arr > open_t[q] ? arr : open_t[q];
                if (stress) {
                    if (XADD(XFMA(durations[q], (1.0 + SIGMA), start), dist_to_depot[q]) > tmax) continue;
                } else {
                    if (XADD(XADD(start, durations[q]), dist_to_depot[q]) > tmax) continue;
                }
                nf += 1.0;
                double v = roll_value(cs.pol, q, t, d, scores, durations, open_t, close_t, dist_to_depot);
                if (best < 0 || v > best_v) { best_v = v; best = q; }
            }
            m.feas[s][step] = nf;
            if (step == KMAX || best < 0) break;
            double d = dist[cur * ld + best + 1];
            double arr = t + d;
            double start = arr > open_t[best] ? arr : open_t[best];
            double sl = close_t[best] - arr;
            slk = step == 0 ? sl : (sl < slk ? sl : slk);
            if (!stress) {
                double sdv = sqrt(rv);
                double pm = sdv > 1e-12 ? XMUL(0.5, erfc((close_t[best] - arr) / XMUL(sdv, SQRT2)))
                                        : (arr > close_t[best] ? 1.0 : 0.0);
                pok = XMUL(pok, (1.0 - pm));
                paw = XFMA(scores[best], pm, paw);
                double sdq = XMUL(SIGMA, durations[best]);
                rv = XFMA(sdq, sdq, rv);
            }
            t = XADD(start, (stress ? XMUL(durations[best], (1.0 + SIGMA)) : durations[best]));
            prz += scores[best];
            cnt += 1.0;
            scratch[best] = true;
            cur = best + 1;
            m.prz[s][step + 1] = prz; m.cnt[s][step + 1] = cnt; m.tim[s][step + 1] = t - fin;
            m.slk[s][step + 1] = slk;
            m.maw[s][step + 1] = 1.0 - pok; m.paw[s][step + 1] = paw; m.dsp[s][step + 1] = sqrt(rv);
        }
        for (int r = step + 1; r <= KMAX; r++) {
            m.prz[s][r] = m.prz[s][step]; m.cnt[s][r] = m.cnt[s][step];
            m.tim[s][r] = m.tim[s][step]; m.slk[s][r] = m.slk[s][step];
            m.feas[s][r] = m.feas[s][step];
            m.maw[s][r] = m.maw[s][step]; m.paw[s][r] = m.paw[s][step];
            m.dsp[s][r] = m.dsp[s][step];
        }
        m.done[s] = 1;
    }
    const int k = cs.k;
    if (cs.stat == PRZ) return m.prz[s][k];
    if (cs.stat == CNT) return m.cnt[s][k];
    if (cs.stat == TIM) return m.tim[s][k];
    if (cs.stat == SLK) return m.slk[s][k];
    if (cs.stat == MAW) return m.maw[s][k];
    if (cs.stat == PAW) return m.paw[s][k];
    if (cs.stat == DSP) return m.dsp[s][k];
    return m.feas[s][k];
}
