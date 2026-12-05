// Persistent kernel that advances all simulations of a launch one decision at a time: simulations that took
// the same decisions share one state, whose candidates and terminals are computed once for all their trees.
#pragma once
#include <cooperative_groups.h>
#include "kernel_terms.cuh"

inline constexpr int VW = MAX_N / 32;

struct TNode {
    int gid, v, cur, nvis;
    double time, total;
    unsigned vis[VW];
};
struct TGroup { long long samp; int mrow, pad; };

__constant__ int16_t col_of[N_TERMS];

struct KArgs {
    const double *scores, *durations, *open_t, *close_t, *dist, *distT, *ratT, *dist_to_depot;
    const int16_t *sperm, *rperm;
    int ld, n, m;
    double tmax;
    const int32_t *ops, *args, *offsets, *lengths;
    const double* grouped_sampled;
    const uint64_t* masks;
    const long long* items;
    long long nitems;
    int T, mask_group;
    const TGroup* grp;
    const uint64_t* rs;
    TNode* nodes[2];
    uint64_t* uni[2];
    int* item_node;
    int16_t* cand;
    int* nF;
    int16_t* alive;
    int* nA;
    long long* coff;
    double* tbuf;
    long long tcap;
    int nsl;
    unsigned long long* hkeys[2];
    int* hvals[2];
    int hmask;
    int* hpos;
    int* counters;
    unsigned long long* fsum;
    int* units;
    double* out;
};

__device__ inline bool visited(const TNode& N, int i) { return (N.vis[i >> 5] >> (i & 31)) & 1u; }

__device__ inline void candidates(const KArgs& a, const TNode* nodes, long long w, int lane) {
    const TNode& N = nodes[w];
    int16_t* cl = a.cand + (size_t)w * a.n;
    int16_t* al = a.alive + (size_t)w * a.n;
    int F = 0, NA = 0;
    for (int base = 0; base < a.n; base += 32) {
        int i = base + lane;
        bool f = false, al_i = false;
        if (i < a.n && !visited(N, i)) {
            al_i = !(a.close_t[i] < N.time) && !(XADD(XADD(N.time, a.durations[i]), a.dist_to_depot[i]) > a.tmax);
            double ta = a.dist[N.cur * a.ld + i + 1];
            double arrival = N.time + ta;
            if (!(arrival > a.close_t[i])) {
                double start = arrival > a.open_t[i] ? arrival : a.open_t[i];
                f = !(start + a.durations[i] + a.dist_to_depot[i] > a.tmax);
            }
        }
        unsigned b = __ballot_sync(0xffffffffu, f);
        if (f) cl[F + __popc(b & ((1u << lane) - 1u))] = (int16_t)i;
        F += __popc(b);
        unsigned ba = __ballot_sync(0xffffffffu, al_i);
        if (al_i) al[NA + __popc(ba & ((1u << lane) - 1u))] = (int16_t)i;
        NA += __popc(ba);
    }
    int u0 = 0;
    const int nu = (F + 31) >> 5;
    if (lane == 0) {
        a.nA[w] = NA;
        a.nF[w] = F;
        a.coff[w] = (long long)atomicAdd(a.fsum, (unsigned long long)F);
        u0 = atomicAdd(&a.counters[2], nu);
    }
    u0 = __shfl_sync(0xffffffffu, u0, 0);
    if (lane < nu) a.units[u0 + lane] = (int)(w * 16 + lane);
}

__device__ inline void terms(const KArgs& a, const TNode* nodes, const uint64_t* uni, long long w, int part, int lane,
                             int16_t* sal, unsigned* sab, Plan* pl, double* tb) {
    const TNode& N = nodes[w];
    const uint64_t rm = uni[w] & a.masks[a.grp[N.gid].mrow];
    const int na = a.nA[w];
    const int16_t* al = a.alive + (size_t)w * a.n;
    for (int k = lane; k < VW; k += 32) sab[k] = 0u;
    __syncwarp();
    for (int k = lane; k < na; k += 32) {
        const int q = al[k];
        sal[k] = (int16_t)q;
        atomicOr(&sab[q >> 5], 1u << (q & 31));
    }
    __syncwarp();
    if (lane == 0) plan(rm, pl);
    __syncwarp();
    const int F = a.nF[w];
    const int16_t* cl = a.cand + (size_t)w * a.n;
    const int remaining = a.m - N.v - 1;
    const double sat = a.tmax > 0.0 ? N.time / a.tmax : 0.0;
    const double vfrac = (double)N.nvis / a.n;
    const double nfeas = (double)F;
    double t[N_TERMS];
    for (int k = 0; k < N_TERMS; k++) t[k] = 0.0;
    const int c = 32 * part + lane;
    if (c < F) {
        fill_dev(cl[c], N.cur, N.time, remaining, a.scores, a.durations, a.open_t, a.close_t, a.dist, a.distT, a.ratT,
                 a.ld, a.dist_to_depot, a.tmax, sal, na, sab, a.sperm, a.rperm, a.n, rm, pl, sat, vfrac, nfeas, t);
        for (uint64_t b = rm; b; b &= b - 1) {
            const int k = __ffsll((long long)b) - 1;
            tb[(size_t)col_of[k] * F + c] = t[k];
        }
    }
    __syncwarp();
}

__device__ inline double eval_dev(const int32_t* ops, const int32_t* args, int len, const double* tc, int F,
                                  uint64_t tm, double* stack) {
    int sp = 0;
    for (int k = 0; k < len; k++) {
        int o = ops[k];
        if (o == -1) {
            int a = args[2 * k];
            stack[sp++] = has(tm, a) ? tc[(size_t)col_of[a] * F] : 0.0;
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

__device__ inline unsigned long long mix(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__device__ inline void choose(const KArgs& a, const TNode* nodes, TNode* next, uint64_t* uni_next,
                              unsigned long long* hkeys, int* hvals, long long w, int nd, const double* tb, int lane) {
    const TNode& N = nodes[nd];
    const long long item = a.items[w];
    const int p = (int)(item / a.T);
    const uint64_t tm = a.masks[p / a.mask_group];
    const int32_t* ops = a.ops + a.offsets[p];
    const int32_t* args = a.args + 2 * (size_t)a.offsets[p];
    const int L = a.lengths[p];
    const int F = a.nF[nd];
    const int16_t* cl = a.cand + (size_t)nd * a.n;
    double stack[MAX_STACK];
    int best = -1;
    double best_pri = -1e300;
    for (int c = lane; c < F; c += 32) {
        double pri = eval_dev(ops, args, L, tb + c, F, tm, stack);
        if (pri != pri) pri = -1e300;
        if (pri > best_pri) { best_pri = pri; best = cl[c]; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        double op = __shfl_xor_sync(0xffffffffu, best_pri, o);
        int oi = __shfl_xor_sync(0xffffffffu, best, o);
        if (oi >= 0 && (best < 0 || op > best_pri || (op == best_pri && oi < best))) { best_pri = op; best = oi; }
    }
    if (lane != 0) return;
    if (best < 0 && N.v + 1 == a.m) {
        a.out[item] = N.total;
        a.hpos[w] = -1;
        return;
    }
    const unsigned long long key = ((unsigned long long)nd << 10) | (unsigned long long)(best + 1);
    int h = (int)(mix(key) & (unsigned long long)a.hmask);
    while (true) {
        unsigned long long prev = atomicCAS(&hkeys[h], ~0ull, key);
        if (prev == ~0ull) {
            int ci = atomicAdd(&a.counters[1], 1);
            hvals[h] = ci;
            TNode C = N;
            if (best >= 0) {
                const double* sampled = a.grouped_sampled + a.grp[N.gid].samp;
                int poi = best + 1;
                double arrival = N.time + a.dist[N.cur * a.ld + poi];
                double start = arrival > a.open_t[best] ? arrival : a.open_t[best];
                C.cur = poi;
                C.time = start + sampled[best];
                C.total = N.total + a.scores[best];
                C.nvis = N.nvis + 1;
                C.vis[best >> 5] |= 1u << (best & 31);
            } else {
                C.v = N.v + 1;
                C.cur = 0;
                C.time = 0.0;
            }
            next[ci] = C;
            uni_next[ci] = 0ull;
            break;
        }
        if (prev == key) break;
        h = (h + 1) & a.hmask;
    }
    a.hpos[w] = h;
}

__global__ static void __launch_bounds__(32 * WARPS, 4) run_kernel(KArgs a) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    __shared__ int16_t sh_al[WARPS][MAX_N];
    __shared__ unsigned sh_ab[WARPS][VW];
    __shared__ Plan sh_plan[WARPS];
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long gt = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long NT = (long long)gridDim.x * blockDim.x;
    const long long gw = gt >> 5, NW = NT >> 5;
    volatile int* ctr = a.counters;
    volatile unsigned long long* vfsum = a.fsum;
    int cur = 0, level = 0;
    long long nn = ctr[0];
    while (nn > 0) {
        const TNode* nodes = a.nodes[cur];
        TNode* next = a.nodes[1 - cur];
        const uint64_t* uni = a.uni[cur];
        uint64_t* uni_next = a.uni[1 - cur];
        unsigned long long* hk = a.hkeys[level & 1];
        int* hv = a.hvals[level & 1];
        for (long long w = gw; w < nn; w += NW) candidates(a, nodes, w, lane);
        unsigned long long* hk2 = a.hkeys[(level + 1) & 1];
        for (long long k = gt; k <= a.hmask; k += NT) hk2[k] = ~0ull;
        grid.sync();
        const long long fs = (long long)*vfsum;
        const long long nunits = ctr[2];
        const long long R = fs > 0 ? (fs + a.tcap - 1) / a.tcap : 1;
        for (long long r = 0; r < R; r++) {
            const long long lo = r * a.tcap;
            for (long long u = gw; u < nunits; u += NW) {
                const int un = a.units[u];
                const long long w = un >> 4;
                const long long o = a.coff[w];
                const long long ch = o / a.tcap < R - 1 ? o / a.tcap : R - 1;
                if (ch != r) continue;
                terms(a, nodes, uni, w, un & 15, lane, sh_al[wib], sh_ab[wib], &sh_plan[wib],
                      a.tbuf + (size_t)(o - lo) * a.nsl);
            }
            grid.sync();
            for (long long w = gw; w < a.nitems; w += NW) {
                const int nd = a.item_node[w];
                if (nd < 0) continue;
                const long long o = a.coff[nd];
                const long long ch = o / a.tcap < R - 1 ? o / a.tcap : R - 1;
                if (ch != r) continue;
                choose(a, nodes, next, uni_next, hk, hv, w, nd, a.tbuf + (size_t)(o - lo) * a.nsl, lane);
            }
            grid.sync();
        }
        const long long nc = ctr[1];
        for (long long w = gt; w < a.nitems; w += NT) {
            if (a.item_node[w] < 0) continue;
            const int h = a.hpos[w];
            if (h < 0) { a.item_node[w] = -1; continue; }
            const int ci = hv[h];
            a.item_node[w] = ci;
            atomicOr((unsigned long long*)&uni_next[ci], (unsigned long long)a.rs[w]);
        }
        if (gt == 0) { *vfsum = 0ull; ctr[2] = 0; }
        grid.sync();
        if (gt == 0) ctr[1] = 0;
        level++;
        cur = 1 - cur;
        nn = nc;
    }
}
