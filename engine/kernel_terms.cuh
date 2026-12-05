// Terminal values of one candidate on the graphics card: the eleven of NS-GP, the state terminals and the
// cells, with the walk of each policy family run once per candidate and read at every horizon it needs.
#pragma once
#include "cells.hpp"
#include "vocab.hpp"

inline constexpr int WARPS = 4;

struct PlanCell { int16_t slot; int8_t stat; int8_t k; };
struct Family { int8_t pol, stress, steps, scan_last, p3, nc, c0, pm, ok, rrow, fm; };
struct Plan {
    int nfam, nk0;
    Family fam[MAX_CELLS];
    PlanCell cell[MAX_CELLS];
    int16_t k0slot[MAX_CELLS];
    int8_t k0stress[MAX_CELLS];
};

__device__ inline void plan(uint64_t rm, Plan* pl) {
    const CellTable& ct = cells();
    pl->nfam = 0;
    pl->nk0 = 0;
    int famof[MAX_CELLS];
    for (int f = 0; f < MAX_CELLS; f++) famof[f] = -1;
    int mk_stat[MAX_CELLS], mk_feas[MAX_CELLS];
    for (int c = 0; c < ct.n; c++) {
        if (!has(rm, N_FIXED + c)) continue;
        const Cell& cs = ct.c[c];
        if (cs.k == 0) {
            pl->k0slot[pl->nk0] = (int16_t)(N_FIXED + c);
            pl->k0stress[pl->nk0] = cs.stress;
            pl->nk0++;
            continue;
        }
        if (famof[cs.slot] < 0) {
            int f = pl->nfam++;
            famof[cs.slot] = f;
            Family& F = pl->fam[f];
            F.pol = cs.pol;
            F.stress = cs.stress;
            F.p3 = 0;
            F.pm = 0;
            F.nc = 0;
            F.fm = 0;
            const int pol = cs.pol;
            F.ok = (int8_t)(pol == RP_TX || pol == RP_TA_HI || pol == RP_TA_LO ? 3
                            : pol == RP_TO_HI || pol == RP_TO_LO || pol == RP_TC_HI || pol == RP_TC_LO ? 2
                            : pol >= RP_SCORE_HI && pol <= RP_DUR_LO ? 1
                            : pol == RP_TR_HI || pol == RP_TR_LO ? 1
                            : pol == RP_SL_HI || pol == RP_TSV_LO || pol == RP_TFV_LO ? 4 : 0);
            F.rrow = (int8_t)(pol == RP_TA_HI ? 1 : pol == RP_TA_LO || pol == RP_TSV_LO ? 2 : pol == RP_TFV_LO ? 3 : 0);
            mk_stat[f] = 0;
            mk_feas[f] = -1;
        }
        int f = famof[cs.slot];
        int k = cs.k;
        if (cs.stat == FEAS) {
            if (k > mk_feas[f]) mk_feas[f] = k;
            pl->fam[f].fm |= (int8_t)(1 << k);
        } else if (k > mk_stat[f]) {
            mk_stat[f] = k;
        }
        if (cs.stat == MAW || cs.stat == PAW || cs.stat == DSP) pl->fam[f].p3 = 1;
        if (cs.stat == MAW || cs.stat == PAW) pl->fam[f].pm = 1;
        pl->fam[f].nc++;
    }
    int c0 = 0;
    for (int f = 0; f < pl->nfam; f++) {
        int u = mk_stat[f] > mk_feas[f] ? mk_stat[f] : mk_feas[f];
        pl->fam[f].steps = (int8_t)u;
        pl->fam[f].scan_last = (int8_t)(mk_feas[f] == u);
        pl->fam[f].c0 = (int8_t)c0;
        c0 += pl->fam[f].nc;
        pl->fam[f].nc = 0;
    }
    for (int c = 0; c < ct.n; c++) {
        if (!has(rm, N_FIXED + c)) continue;
        const Cell& cs = ct.c[c];
        if (cs.k == 0) continue;
        int f = famof[cs.slot];
        PlanCell& w = pl->cell[pl->fam[f].c0 + pl->fam[f].nc++];
        w.slot = (int16_t)(N_FIXED + c);
        w.stat = cs.stat;
        w.k = cs.k;
    }
}

__device__ inline double stat_value(int stat, double prz, double cnt, double t, double fin, double slk, double pok,
                                    double paw, double rv, double nf) {
    if (stat == PRZ) return prz;
    if (stat == CNT) return cnt;
    if (stat == TIM) return t - fin;
    if (stat == SLK) return slk;
    if (stat == MAW) return 1.0 - pok;
    if (stat == PAW) return paw;
    if (stat == DSP) return sqrt(rv);
    return nf;
}

__device__ inline double ns_dev(int i, double fin, const double* durations, const double* open_t,
                                const double* close_t, const double* distT, const double* ratT, int ld,
                                const double* dist_to_depot, const int16_t* alive, int na, double tmax) {
    int p = i + 1;
    double total = 0.0;
    for (int qa = 0; qa < na; qa++) {
        const int j = alive[qa];
        if (j == i) continue;
        double d = distT[(j + 1) * ld + p];
        if (d < 1e-10) continue;
        double arrival = fin + d;
        if (arrival > close_t[j]) continue;
        double start = arrival > open_t[j] ? arrival : open_t[j];
        if (XADD(XADD(start, durations[j]), dist_to_depot[j]) > tmax) continue;
        total = XADD(total, ratT[(j + 1) * ld + p]);
    }
    return total;
}

__device__ inline void fill_dev(int i, int current, double current_time, int remaining, const double* scores,
                                const double* durations, const double* open_t, const double* close_t,
                                const double* dist, const double* distT, const double* ratT, int ld,
                                const double* dist_to_depot, double tmax, const int16_t* alive, int na,
                                const unsigned* ab, const int16_t* sperm, const int16_t* rperm, int n, uint64_t rm,
                                const Plan* pl, double sat, double vfrac, double nfeas, double* terms) {
    double ta = dist[current * ld + i + 1];
    double to = open_t[i] - current_time;
    double tc = close_t[i] - current_time;
    double tsv = to > ta ? to : ta;
    double tfv = tsv + durations[i];
    terms[0] = scores[i];
    terms[1] = durations[i];
    terms[2] = to;
    terms[3] = tc;
    terms[4] = ta;
    terms[5] = dist_to_depot[i];
    terms[6] = tsv;
    terms[7] = tfv;
    terms[8] = tc - ta;
    terms[9] = XFMA((double)remaining, tmax, (tmax - current_time));
    double fin = current_time + tfv;
    if (has(rm, 10)) terms[10] = ns_dev(i, fin, durations, open_t, close_t, distT, ratT, ld, dist_to_depot, alive, na, tmax);
    if (has(rm, 11)) terms[11] = sat;
    if (has(rm, 12)) terms[12] = vfrac;
    if (has(rm, 13)) terms[13] = nfeas;

    for (int c = 0; c < pl->nk0; c++) {
        bool stress = pl->k0stress[c] != 0;
        double t0 = stress ? XFMA(SIGMA, durations[i], fin) : fin;
        int cur0 = i + 1;
        double nf0 = 0.0;
        for (int qa = 0; qa < na; qa++) {
            const int q = alive[qa];
            if (q == i) continue;
            double d = distT[(q + 1) * ld + cur0];
            if (stress && d < EPS) continue;
            double arr = t0 + d;
            if (arr > close_t[q]) continue;
            double start = arr > open_t[q] ? arr : open_t[q];
            double dur_q = stress ? XMUL(durations[q], (1.0 + SIGMA)) : durations[q];
            if (XADD(XADD(start, dur_q), dist_to_depot[q]) > tmax) continue;
            nf0 += 1.0;
        }
        terms[pl->k0slot[c]] = nf0;
    }

    for (int f = 0; f < pl->nfam; f++) {
        const Family F = pl->fam[f];
        const PlanCell* cl = pl->cell + F.c0;
        bool stress = F.stress != 0;
        int pol = F.pol;
        double t = stress ? XFMA(SIGMA, durations[i], fin) : fin;
        int cur = i + 1;
        double prz = 0.0, cnt = 0.0, slk = 0.0;
        double pok = 1.0, paw = 0.0, rv = 0.0;
        if (F.p3) {
            double sd0 = XMUL(SIGMA, durations[i]);
            rv = XMUL(sd0, sd0);
        }
        int wl[KMAX];
        int nw = 0;
        int step = 0;
        for (;; step++) {
            if (step == F.steps && !F.scan_last) break;
            int best = -1;
            double best_v = 0.0;
            double nf = 0.0;
            if (F.ok == 0 || ((F.fm >> step) & 1)) {
                for (int qa = 0; qa < na; qa++) {
                    const int q = alive[qa];
                    if (q == i) continue;
                    bool inw = false;
                    for (int w = 0; w < nw; w++) inw = inw || wl[w] == q;
                    if (inw) continue;
                    double d = distT[(q + 1) * ld + cur];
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
                    double v = pol == RP_TX ? ratT[(q + 1) * ld + cur]
                                            : roll_value(pol, q, t, d, scores, durations, open_t, close_t, dist_to_depot);
                    if (best < 0 || v > best_v) { best_v = v; best = q; }
                }
            } else {
                const int16_t* ord = F.ok == 3 || (F.ok == 4 && pol != RP_SL_HI)
                                         ? rperm + ((size_t)F.rrow * (n + 1) + cur) * n
                                         : sperm + (size_t)(F.ok == 4 ? (int)RP_TC_HI : pol) * n;
                for (int k = 0; k < n; k++) {
                    const int q = ord[k];
                    if (F.ok == 2 && best >= 0) {
                        double v = roll_value(pol, q, t, 0.0, scores, durations, open_t, close_t, dist_to_depot);
                        if (v < best_v) break;
                    }
                    if (F.ok == 4 && best >= 0) {
                        double b;
                        if (pol == RP_SL_HI) {
                            b = close_t[q] - t;
                        } else {
                            const double dq = distT[(q + 1) * ld + cur];
                            b = pol == RP_TSV_LO ? -dq : -(dq + durations[q]);
                        }
                        if (b < best_v) break;
                    }
                    if (!((ab[q >> 5] >> (q & 31)) & 1u)) continue;
                    if (q == i) continue;
                    bool inw = false;
                    for (int w = 0; w < nw; w++) inw = inw || wl[w] == q;
                    if (inw) continue;
                    double d = distT[(q + 1) * ld + cur];
                    if (stress && d < EPS) continue;
                    double arr = t + d;
                    if (arr > close_t[q]) continue;
                    double start = arr > open_t[q] ? arr : open_t[q];
                    if (stress) {
                        if (XADD(XFMA(durations[q], (1.0 + SIGMA), start), dist_to_depot[q]) > tmax) continue;
                    } else {
                        if (XADD(XADD(start, durations[q]), dist_to_depot[q]) > tmax) continue;
                    }
                    if (F.ok == 4) {
                        double v = roll_value(pol, q, t, d, scores, durations, open_t, close_t, dist_to_depot);
                        if (best < 0 || v > best_v || (v == best_v && q < best)) { best_v = v; best = q; }
                        continue;
                    }
                    if (best < 0) {
                        best = q;
                        if (F.ok != 2) break;
                        best_v = roll_value(pol, q, t, d, scores, durations, open_t, close_t, dist_to_depot);
                    } else if (q < best) {
                        best = q;
                    }
                }
            }
            for (int c = 0; c < F.nc; c++)
                if (cl[c].stat == FEAS && cl[c].k == step) terms[cl[c].slot] = nf;
            if (best < 0) {
                for (int c = 0; c < F.nc; c++)
                    if (cl[c].k > step) terms[cl[c].slot] = stat_value(cl[c].stat, prz, cnt, t, fin, slk, pok, paw, rv, nf);
                break;
            }
            if (step == F.steps) break;
            double d = dist[cur * ld + best + 1];
            double arr = t + d;
            double start = arr > open_t[best] ? arr : open_t[best];
            double sl = close_t[best] - arr;
            slk = step == 0 ? sl : (sl < slk ? sl : slk);
            if (!stress && F.p3) {
                if (F.pm) {
                    double sdv = sqrt(rv);
                    double pm = sdv > 1e-12 ? XMUL(0.5, erfc((close_t[best] - arr) / XMUL(sdv, SQRT2)))
                                            : (arr > close_t[best] ? 1.0 : 0.0);
                    pok = XMUL(pok, (1.0 - pm));
                    paw = XFMA(scores[best], pm, paw);
                }
                double sdq = XMUL(SIGMA, durations[best]);
                rv = XFMA(sdq, sdq, rv);
            }
            t = XADD(start, (stress ? XMUL(durations[best], (1.0 + SIGMA)) : durations[best]));
            prz += scores[best];
            cnt += 1.0;
            wl[nw++] = best;
            cur = best + 1;
            for (int c = 0; c < F.nc; c++)
                if (cl[c].stat != FEAS && cl[c].k == step + 1)
                    terms[cl[c].slot] = stat_value(cl[c].stat, prz, cnt, t, fin, slk, pok, paw, rv, 0.0);
        }
    }
}
