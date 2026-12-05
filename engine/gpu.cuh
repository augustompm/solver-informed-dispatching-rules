// Host side of the graphics-card simulation: uploads the instance, packs the trees, merges identical runs and
// launches the persistent kernel; returns one prize per tree and scenario.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <unordered_map>
#include <vector>
#include "kernel.cuh"
#include "sim.hpp"
#include "vocab.hpp"

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    std::exit(2); } } while (0)

struct Packed {
    std::vector<int32_t> ops, args, offsets, lengths;
};

inline Packed pack(const std::vector<NodeP>& trees) {
    std::vector<Compiled> cs(trees.size());
    #pragma omp parallel for schedule(dynamic, 256)
    for (long long i = 0; i < (long long)trees.size(); i++) cs[i] = compile(trees[i]);
    size_t total = 0;
    for (auto& c : cs) total += c.ops.size();
    Packed pk;
    pk.ops.reserve(total);
    pk.args.reserve(2 * total);
    pk.offsets.reserve(trees.size());
    pk.lengths.reserve(trees.size());
    int32_t off = 0;
    for (auto& c : cs) {
        pk.offsets.push_back(off);
        pk.lengths.push_back((int32_t)c.ops.size());
        for (size_t k = 0; k < c.ops.size(); k++) {
            pk.ops.push_back(c.ops[k]);
            pk.args.push_back(c.args[k][0]);
            pk.args.push_back(c.args[k][1]);
        }
        off += (int32_t)c.ops.size();
    }
    return pk;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CHECK(cudaMalloc(&d, (v.empty() ? 1 : v.size()) * sizeof(T)));
    if (!v.empty()) CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
struct Buf {
    T* p = nullptr;
    size_t cap = 0;
    T* need(size_t k) {
        if (k > cap) {
            if (p) cudaFree(p);
            cap = k + k / 2 + 1024;
            CHECK(cudaMalloc(&p, cap * sizeof(T)));
        }
        return p;
    }
    ~Buf() { if (p) cudaFree(p); }
};

inline void fail(const std::string& msg) {
    std::fprintf(stderr, "%s\n", msg.c_str());
    std::exit(2);
}

struct Gpu {
    const SimData& sd;
    double *d_sc, *d_du, *d_ot, *d_ct, *d_dm, *d_d2, *d_ratT, *d_distT;
    int16_t *d_sperm, *d_rperm;
    Buf<TNode> b_nodes[2];
    Buf<uint64_t> b_uni[2];
    Buf<unsigned long long> b_hkeys, b_fsum;
    Buf<int> b_hvals, b_hpos, b_inode, b_nF, b_counters, b_units, b_nA;
    Buf<long long> b_coff;
    Buf<int16_t> b_cand, b_alive;
    Buf<double> b_tbuf;
    int blocks = 0;

    explicit Gpu(const SimData& data) : sd(data) {
        for (const std::vector<double>* v : {&sd.durations, &sd.dist, &sd.dist_to_depot})
            for (double x : *v)
                if (!(x >= 0.0)) fail("instance with a negative or missing duration or distance");
        for (const std::vector<double>* v : {&sd.scores, &sd.open_t, &sd.close_t})
            for (double x : *v)
                if (x != x) fail("instance with a missing prize or window");
        d_sc = upload(sd.scores);
        d_du = upload(sd.durations);
        d_ot = upload(sd.open_t);
        d_ct = upload(sd.close_t);
        d_dm = upload(sd.dist);
        d_d2 = upload(sd.dist_to_depot);
        const int n = sd.n, ld = sd.ld;
        std::vector<double> ratT(sd.dist.size(), 0.0), distT(sd.dist.size(), 0.0);
        for (int a = 0; a <= n; a++)
            for (int q = 0; q < n; q++) {
                double d = sd.dist[(size_t)a * ld + q + 1];
                ratT[(size_t)(q + 1) * ld + a] = sd.scores[q] / (d > EPS ? d : EPS);
            }
        for (int a = 0; a <= n; a++)
            for (int b = 0; b <= n; b++) distT[(size_t)b * ld + a] = sd.dist[(size_t)a * ld + b];
        d_ratT = upload(ratT);
        d_distT = upload(distT);
        auto order = [n](auto value) {
            std::vector<int16_t> o(n);
            for (int q = 0; q < n; q++) o[q] = (int16_t)q;
            std::sort(o.begin(), o.end(), [&](int16_t x, int16_t y) {
                double vx = value(x), vy = value(y);
                return vx > vy || (vx == vy && x < y);
            });
            return o;
        };
        std::vector<int16_t> sperm((size_t)N_POL * n), rperm((size_t)4 * (n + 1) * n);
        for (int p = 0; p < N_POL; p++) {
            std::vector<int16_t> o;
            switch (p) {
                case RP_SCORE_HI: o = order([&](int q) { return sd.scores[q]; }); break;
                case RP_SCORE_LO: o = order([&](int q) { return -sd.scores[q]; }); break;
                case RP_DUR_HI: o = order([&](int q) { return sd.durations[q]; }); break;
                case RP_DUR_LO: o = order([&](int q) { return -sd.durations[q]; }); break;
                case RP_TO_HI: o = order([&](int q) { return sd.open_t[q]; }); break;
                case RP_TO_LO: o = order([&](int q) { return -sd.open_t[q]; }); break;
                case RP_TC_HI: o = order([&](int q) { return sd.close_t[q]; }); break;
                case RP_TC_LO: o = order([&](int q) { return -sd.close_t[q]; }); break;
                case RP_TR_HI: o = order([&](int q) { return sd.dist_to_depot[q]; }); break;
                case RP_TR_LO: o = order([&](int q) { return -sd.dist_to_depot[q]; }); break;
                default: continue;
            }
            std::copy(o.begin(), o.end(), sperm.begin() + (size_t)p * n);
        }
        for (int a = 0; a <= n; a++) {
            std::vector<int16_t> o0 = order([&](int q) { return ratT[(size_t)(q + 1) * ld + a]; });
            std::vector<int16_t> o1 = order([&](int q) { return sd.dist[(size_t)a * ld + q + 1]; });
            std::vector<int16_t> o2 = order([&](int q) { return -sd.dist[(size_t)a * ld + q + 1]; });
            std::vector<int16_t> o3 = order([&](int q) { return -(sd.dist[(size_t)a * ld + q + 1] + sd.durations[q]); });
            std::copy(o0.begin(), o0.end(), rperm.begin() + ((size_t)0 * (n + 1) + a) * n);
            std::copy(o1.begin(), o1.end(), rperm.begin() + ((size_t)1 * (n + 1) + a) * n);
            std::copy(o2.begin(), o2.end(), rperm.begin() + ((size_t)2 * (n + 1) + a) * n);
            std::copy(o3.begin(), o3.end(), rperm.begin() + ((size_t)3 * (n + 1) + a) * n);
        }
        d_sperm = upload(sperm);
        d_rperm = upload(rperm);
    }

    ~Gpu() {
        cudaFree(d_sc); cudaFree(d_du); cudaFree(d_ot); cudaFree(d_ct);
        cudaFree(d_dm); cudaFree(d_d2); cudaFree(d_ratT); cudaFree(d_distT);
        cudaFree(d_sperm); cudaFree(d_rperm);
    }

    std::vector<double> run(const Packed& pk, const std::vector<double>& samples, int T, int group, int mask_group,
                            const std::vector<uint64_t>& masks) {
        CHECK(cudaMemcpyToSymbol(cell_table_dev, &registry().table, sizeof(CellTable)));
        const int n = sd.n;
        const int P = (int)pk.offsets.size();
        const long long tot = (long long)P * T;
        std::vector<long long> rep((size_t)tot), items;
        items.reserve((size_t)tot);
        {
            std::unordered_map<std::string, long long> seen;
            seen.reserve((size_t)tot * 2);
            std::string k;
            for (long long it = 0; it < tot; it++) {
                int p = (int)(it / T), s = (int)(it % T);
                int hdr[4] = {p / group, p / mask_group, s, pk.lengths[p]};
                k.assign((const char*)hdr, sizeof hdr);
                k.append((const char*)(pk.ops.data() + pk.offsets[p]), (size_t)pk.lengths[p] * sizeof(int32_t));
                k.append((const char*)(pk.args.data() + 2 * (size_t)pk.offsets[p]),
                         (size_t)pk.lengths[p] * 2 * sizeof(int32_t));
                auto ins = seen.emplace(k, it);
                rep[it] = ins.first->second;
                if (ins.second) items.push_back(it);
            }
        }
        const long long nitems = (long long)items.size();
        std::vector<double> out((size_t)tot);
        if (nitems == 0) return out;

        std::vector<uint64_t> rs((size_t)nitems, 0), runi;
        std::vector<int> inode((size_t)nitems);
        std::vector<TGroup> grp;
        std::vector<TNode> roots;
        uint64_t all = 0;
        {
            std::unordered_map<long long, int> gidx;
            for (long long w = 0; w < nitems; w++) {
                long long it = items[w];
                int p = (int)(it / T), s = (int)(it % T);
                int g = p / group, mr = p / mask_group;
                long long key = ((long long)g * ((long long)masks.size() + 1) + mr) * T + s;
                auto ins = gidx.emplace(key, (int)grp.size());
                if (ins.second) {
                    grp.push_back(TGroup{((long long)g * T + s) * n, mr, 0});
                    TNode r;
                    std::memset(&r, 0, sizeof r);
                    r.gid = ins.first->second;
                    roots.push_back(r);
                    runi.push_back(0);
                }
                int gid = ins.first->second;
                inode[w] = gid;
                for (int j = 0; j < pk.lengths[p]; j++) {
                    size_t q = (size_t)pk.offsets[p] + j;
                    if (pk.ops[q] != -1) continue;
                    int a = pk.args[2 * q];
                    if (has(masks[mr], a)) rs[w] |= 1ull << a;
                }
                runi[gid] |= rs[w];
                all |= rs[w];
            }
        }
        int16_t cols[N_TERMS];
        int nsl = 0;
        for (int k = 0; k < N_TERMS; k++) cols[k] = has(all, k) ? (int16_t)nsl++ : (int16_t)-1;
        if (nsl == 0) nsl = 1;
        CHECK(cudaMemcpyToSymbol(col_of, cols, sizeof cols));

        int32_t *d_ops = upload(pk.ops), *d_args = upload(pk.args);
        int32_t *d_off = upload(pk.offsets), *d_len = upload(pk.lengths);
        double* d_sp = upload(samples);
        uint64_t* d_mask = upload(masks);
        long long* d_items = upload(items);
        uint64_t* d_rs = upload(rs);
        TGroup* d_grp = upload(grp);
        double* d_out = nullptr;
        CHECK(cudaMalloc(&d_out, (size_t)tot * sizeof(double)));
        int hsize = 1024;
        while (hsize < 2 * nitems) hsize <<= 1;
        int* d_inode = b_inode.need((size_t)nitems);
        CHECK(cudaMemcpy(d_inode, inode.data(), inode.size() * sizeof(int), cudaMemcpyHostToDevice));
        size_t ncap = (size_t)(nitems > (long long)roots.size() ? nitems : (long long)roots.size());
        KArgs ka;
        ka.scores = d_sc; ka.durations = d_du; ka.open_t = d_ot; ka.close_t = d_ct; ka.dist = d_dm;
        ka.distT = d_distT; ka.ratT = d_ratT; ka.sperm = d_sperm; ka.rperm = d_rperm; ka.dist_to_depot = d_d2;
        ka.ld = sd.ld; ka.n = n; ka.m = sd.m; ka.tmax = sd.tmax;
        ka.ops = d_ops; ka.args = d_args; ka.offsets = d_off; ka.lengths = d_len;
        ka.grouped_sampled = d_sp; ka.masks = d_mask; ka.items = d_items; ka.nitems = nitems; ka.T = T;
        ka.mask_group = mask_group; ka.grp = d_grp; ka.rs = d_rs;
        ka.nodes[0] = b_nodes[0].need(ncap); ka.nodes[1] = b_nodes[1].need(ncap);
        ka.uni[0] = b_uni[0].need(ncap); ka.uni[1] = b_uni[1].need(ncap);
        ka.item_node = d_inode;
        ka.cand = b_cand.need(ncap * (size_t)n);
        ka.nF = b_nF.need(ncap);
        ka.alive = b_alive.need(ncap * (size_t)n);
        ka.nA = b_nA.need(ncap);
        ka.coff = b_coff.need(ncap);
        long long tcap = (256ll << 20) / (8ll * nsl) - n;
        if (tcap < 4096) tcap = 4096;
        ka.tcap = tcap;
        ka.tbuf = b_tbuf.need((size_t)(tcap + n) * nsl);
        ka.nsl = nsl;
        ka.hkeys[0] = b_hkeys.need(2 * (size_t)hsize); ka.hkeys[1] = ka.hkeys[0] + hsize;
        ka.hvals[0] = b_hvals.need(2 * (size_t)hsize); ka.hvals[1] = ka.hvals[0] + hsize;
        ka.hmask = hsize - 1;
        ka.hpos = b_hpos.need((size_t)nitems);
        ka.counters = b_counters.need(3);
        ka.units = b_units.need(ncap * 16);
        ka.fsum = b_fsum.need(1);
        ka.out = d_out;
        CHECK(cudaMemcpy(ka.nodes[0], roots.data(), roots.size() * sizeof(TNode), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ka.uni[0], runi.data(), runi.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(ka.hkeys[0], 0xff, (size_t)hsize * sizeof(unsigned long long)));
        int c0[3] = {(int)roots.size(), 0, 0};
        CHECK(cudaMemcpy(ka.counters, c0, sizeof c0, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(ka.fsum, 0, sizeof(unsigned long long)));
        if (blocks == 0) {
            int dev = 0, sms = 0, per = 0, coop = 0;
            CHECK(cudaGetDevice(&dev));
            CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
            if (!coop) fail("the graphics card has no cooperative launch");
            CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, run_kernel, 32 * WARPS, 0));
            blocks = per * sms;
        }
        void* kargs[] = {(void*)&ka};
        CHECK(cudaLaunchCooperativeKernel((const void*)run_kernel, dim3((unsigned)blocks), dim3(32 * WARPS), kargs, 0, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<double> dout((size_t)tot);
        CHECK(cudaMemcpy(dout.data(), d_out, dout.size() * sizeof(double), cudaMemcpyDeviceToHost));
        for (long long it = 0; it < tot; it++) out[it] = dout[rep[it]];
        cudaFree(d_ops); cudaFree(d_args); cudaFree(d_off); cudaFree(d_len);
        cudaFree(d_sp); cudaFree(d_mask); cudaFree(d_items); cudaFree(d_rs); cudaFree(d_grp); cudaFree(d_out);
        return out;
    }
};
