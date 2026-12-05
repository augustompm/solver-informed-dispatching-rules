// Genetic algorithm of the published method over the subsets of one candidate list: each subset is scored by
// short GP runs on the eleven terminals of NS-GP plus the subset; the best few are confirmed on more seeds.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../engine/gp.hpp"
#include "../engine/gpu.cuh"

static constexpr long long TRAIN_SEED = 2000000;
static constexpr int N_TRAIN = 64;
static constexpr int PROXY = 16;
static constexpr int PGENS = 51;
static constexpr int CONFIRM = 30;
static constexpr int GENS = 50;
static constexpr int STAG = 10;
static constexpr int TOP = 6;
static constexpr int BATCH = 13;
static constexpr int NP = 13;
static constexpr double PM = 0.5;

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream ss(s);
    std::string w;
    while (std::getline(ss, w, ',')) {
        size_t a = w.find_first_not_of(' ');
        size_t b = w.find_last_not_of(' ');
        if (a != std::string::npos) out.push_back(w.substr(a, b - a + 1));
    }
    return out;
}

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string inst, uni_arg, cache_path, xcache_path;
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 < argc && a == "--universe") uni_arg = argv[++i];
        else if (i + 1 < argc && a == "--cache") cache_path = argv[++i];
        else if (i + 1 < argc && a == "--xcache") xcache_path = argv[++i];
        else if (a == "--gate") gate = true;
        else if (a[0] != '-' && inst.empty()) inst = a;
        else fail("unknown argument " + a);
    }
    std::vector<std::string> uni = split(uni_arg);
    const int nb = (int)uni.size();
    if (inst.empty() || nb == 0 || nb > 30 || (!gate && cache_path.empty()))
        fail("usage: ga <inst> --universe A,B,... (--gate | --cache file [--xcache file])");
    for (auto& t : uni)
        if (term_index(t) < 0) fail("unknown terminal " + t);

    SimData sd(load_instance(inst), 3);
    Gpu gpu(sd);
    const std::vector<double> blk = scenarios(sd, N_TRAIN, TRAIN_SEED);
    Gp base;
    const int ps = base.population, T = base.scenarios;
    Mt19937 rng(20260714);

    auto vocab_of = [&](uint32_t g) {
        std::vector<std::string> v = BASE_TERMS;
        for (int b = 0; b < nb; b++)
            if (g >> b & 1) v.push_back(uni[b]);
        return v;
    };
    auto name_of = [&](uint32_t g) {
        std::string s;
        for (int b = 0; b < nb; b++)
            if (g >> b & 1) s += (s.empty() ? "" : ",") + uni[b];
        return s.empty() ? std::string("(base)") : s;
    };
    auto nbits = [](uint32_t g) { int c = 0; while (g) { c += g & 1; g >>= 1; } return c; };

    long evals = 0;
    auto batch_score = [&](const std::vector<uint32_t>& gs, int n, int ng, int s0) {
        const int K = (int)gs.size();
        std::vector<std::vector<double>> res(K);
        for (int k0 = 0; k0 < K; k0 += BATCH) {
            const int kb = std::min(BATCH, K - k0);
            std::vector<Gp> gps(kb, base);
            std::vector<uint64_t> masks(kb);
            for (int k = 0; k < kb; k++) {
                gps[k].terms = vocab_of(gs[k0 + k]);
                masks[k] = term_mask(gps[k].terms);
            }
            std::vector<std::vector<Mt19937>> rngs(kb);
            std::vector<std::vector<std::vector<NodeP>>> pops(kb);
            for (int k = 0; k < kb; k++) {
                for (int s = 0; s < n; s++) rngs[k].emplace_back((uint64_t)(s + s0));
                pops[k].resize(n);
            }
            #pragma omp parallel for collapse(2) schedule(dynamic)
            for (int k = 0; k < kb; k++)
                for (int s = 0; s < n; s++) pops[k][s] = ramped(gps[k], rngs[k][s]);
            auto fitness = [&](int gen) {
                std::vector<NodeP> all;
                all.reserve((size_t)kb * n * ps);
                for (int k = 0; k < kb; k++)
                    for (int s = 0; s < n; s++)
                        for (auto& t : pops[k][s]) all.push_back(t);
                std::vector<double> grouped((size_t)kb * n * T * sd.n);
                for (int k = 0; k < kb; k++)
                    for (int s = 0; s < n; s++) {
                        std::vector<double> one = scenarios(sd, T, (long long)(s + s0) * 10000 + gen);
                        std::copy(one.begin(), one.end(), grouped.begin() + ((size_t)k * n + s) * T * sd.n);
                    }
                std::vector<double> out = gpu.run(pack(all), grouped, T, ps, n * ps, masks);
                std::vector<std::vector<std::vector<double>>> f(kb);
                for (int k = 0; k < kb; k++) {
                    f[k].assign(n, std::vector<double>(ps));
                    for (int s = 0; s < n; s++)
                        for (int p = 0; p < ps; p++) {
                            double acc = 0.0;
                            for (int t = 0; t < T; t++) acc += out[(((size_t)k * n + s) * ps + p) * T + t];
                            f[k][s][p] = acc / T;
                        }
                }
                return f;
            };
            for (int gen = 0; gen < ng; gen++) {
                auto f = fitness(gen);
                if (gen < ng - 1) {
                    #pragma omp parallel for collapse(2) schedule(dynamic)
                    for (int k = 0; k < kb; k++)
                        for (int s = 0; s < n; s++) pops[k][s] = step(pops[k][s], f[k][s], rngs[k][s], gps[k]);
                }
            }
            auto ff = fitness(ng);
            std::vector<NodeP> finals;
            for (int k = 0; k < kb; k++)
                for (int s = 0; s < n; s++) {
                    int b = 0;
                    for (int p = 1; p < ps; p++)
                        if (ff[k][s][p] > ff[k][s][b]) b = p;
                    finals.push_back(pops[k][s][b]);
                }
            std::vector<double> blk_rep;
            for (int k = 0; k < kb; k++) blk_rep.insert(blk_rep.end(), blk.begin(), blk.end());
            std::vector<double> fits = gpu.run(pack(finals), blk_rep, N_TRAIN, n, n, masks);
            for (int k = 0; k < kb; k++) {
                std::vector<double> per(n);
                for (int s = 0; s < n; s++) {
                    double acc = 0.0;
                    for (int t = 0; t < N_TRAIN; t++) acc += fits[((size_t)k * n + s) * N_TRAIN + t];
                    per[s] = acc / N_TRAIN;
                }
                res[k0 + k] = per;
            }
            evals += kb;
        }
        return res;
    };

    auto seq_score = [&](uint32_t g, int n, int ng) {
        Gp one = base;
        one.terms = vocab_of(g);
        const uint64_t mask = term_mask(one.terms);
        std::vector<Mt19937> rngs;
        for (int s = 0; s < n; s++) rngs.emplace_back((uint64_t)s);
        std::vector<std::vector<NodeP>> pops(n);
        for (int s = 0; s < n; s++) pops[s] = ramped(one, rngs[s]);
        auto fitness = [&](int gen) {
            std::vector<NodeP> all;
            for (auto& p : pops)
                for (auto& t : p) all.push_back(t);
            std::vector<double> grouped((size_t)n * T * sd.n);
            for (int s = 0; s < n; s++) {
                std::vector<double> d = scenarios(sd, T, (long long)s * 10000 + gen);
                std::copy(d.begin(), d.end(), grouped.begin() + (size_t)s * T * sd.n);
            }
            std::vector<double> out = gpu.run(pack(all), grouped, T, ps, (int)all.size(), {mask});
            std::vector<std::vector<double>> f(n, std::vector<double>(ps));
            for (int s = 0; s < n; s++)
                for (int p = 0; p < ps; p++) {
                    double acc = 0.0;
                    for (int t = 0; t < T; t++) acc += out[((size_t)s * ps + p) * T + t];
                    f[s][p] = acc / T;
                }
            return f;
        };
        for (int gen = 0; gen < ng; gen++) {
            auto f = fitness(gen);
            if (gen < ng - 1)
                for (int s = 0; s < n; s++) pops[s] = step(pops[s], f[s], rngs[s], one);
        }
        auto ff = fitness(ng);
        std::vector<NodeP> finals;
        for (int s = 0; s < n; s++) {
            int b = 0;
            for (int p = 1; p < ps; p++)
                if (ff[s][p] > ff[s][b]) b = p;
            finals.push_back(pops[s][b]);
        }
        std::vector<double> fits = gpu.run(pack(finals), blk, N_TRAIN, n, n, {mask});
        std::vector<double> per(n);
        for (int s = 0; s < n; s++) {
            double acc = 0.0;
            for (int t = 0; t < N_TRAIN; t++) acc += fits[(size_t)s * N_TRAIN + t];
            per[s] = acc / N_TRAIN;
        }
        return per;
    };

    if (gate) {
        const uint32_t full = (1u << nb) - 1u;
        std::vector<uint32_t> gset = {0u, full, 1u << 0, 1u << (nb > 7 ? 7 : nb - 1),
                                      (1u << 1) | (1u << (nb > 4 ? 4 : 0)) | (1u << (nb > 9 ? 9 : 0))};
        const int gn = 4, gng = 5;
        std::printf("# gate %s | %zu subsets | %d seeds x %d generations\n", inst.c_str(), gset.size(), gn, gng);
        auto bat = batch_score(gset, gn, gng, 0);
        long long cmp = 0, bad = 0;
        for (size_t i = 0; i < gset.size(); i++) {
            auto ref = seq_score(gset[i], gn, gng);
            for (int s = 0; s < gn; s++) {
                cmp++;
                if (bat[i][s] != ref[s]) bad++;
            }
            std::printf("  subset [%s] batched %.6f one by one %.6f\n", name_of(gset[i]).c_str(), bat[i][0], ref[0]);
        }
        std::printf("GATE compared %lld | mismatches %lld | %s\n", cmp, bad, bad == 0 ? "GATE_PASS" : "GATE_FAIL");
        return bad == 0 ? 0 : 1;
    }

    std::map<uint32_t, std::vector<double>> cache, cache_conf;
    auto mean_of = [](const std::vector<double>& v) {
        double a = 0.0;
        for (double x : v) a += x;
        return a / v.size();
    };

    std::string uni_join;
    for (int b = 0; b < nb; b++) uni_join += (b ? "," : "") + uni[b];
    std::FILE* cache_fp = std::fopen(cache_path.c_str(), "w");
    if (!cache_fp) fail("cannot write " + cache_path);
    std::fprintf(cache_fp, "# gacache v1 %s uni=%s proxy=%d pgens=%d confirm=%d cgens=%d\n", inst.c_str(),
                 uni_join.c_str(), PROXY, PGENS, CONFIRM, base.generations);
    auto cache_append = [&](const char* kind, uint32_t g, const std::vector<double>& v) {
        std::fprintf(cache_fp, "%s %x %d", kind, g, (int)v.size());
        for (double x : v) std::fprintf(cache_fp, " %a", x);
        std::fprintf(cache_fp, "\n");
    };

    std::map<std::string, std::vector<double>> xP, xC;
    int xfd = -1;
    off_t xoff = 0;
    const std::string xhdr = "# gaxcache v1 " + inst + " proxy=" + std::to_string(PROXY) + " pgens=" +
                             std::to_string(PGENS) + " confirm=" + std::to_string(CONFIRM) + " cgens=" +
                             std::to_string(base.generations) + " cseed0=0";
    auto xrefresh = [&]() {
        if (xfd < 0) return;
        struct stat st;
        if (fstat(xfd, &st) != 0) fail("cannot read " + xcache_path);
        if (st.st_size <= xoff) return;
        std::string buf((size_t)(st.st_size - xoff), '\0');
        ssize_t r = pread(xfd, &buf[0], buf.size(), xoff);
        if (r < 0) fail("cannot read " + xcache_path);
        buf.resize((size_t)r);
        size_t last = buf.rfind('\n');
        if (last == std::string::npos) return;
        std::istringstream in(buf.substr(0, last + 1));
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string kind, names, tok;
            int n;
            if (!(ls >> kind >> n >> names) || (kind != "P" && kind != "C")) fail("bad line in " + xcache_path);
            std::vector<double> v;
            while ((int)v.size() < n && ls >> tok) v.push_back(std::strtod(tok.c_str(), nullptr));
            if ((int)v.size() != n) fail("bad line in " + xcache_path);
            (kind == "P" ? xP : xC)[names] = v;
        }
        xoff += (off_t)(last + 1);
    };
    if (!xcache_path.empty()) {
        xfd = open(xcache_path.c_str(), O_RDWR | O_CREAT | O_APPEND, 0644);
        if (xfd < 0) fail("cannot open " + xcache_path);
        flock(xfd, LOCK_EX);
        struct stat st;
        if (fstat(xfd, &st) != 0) fail("cannot read " + xcache_path);
        if (st.st_size == 0) {
            std::string h = xhdr + "\n";
            if (write(xfd, h.data(), h.size()) != (ssize_t)h.size()) fail("cannot write " + xcache_path);
        }
        char hb[512] = {0};
        ssize_t r = pread(xfd, hb, sizeof hb - 1, 0);
        flock(xfd, LOCK_UN);
        std::string first(hb, r > 0 ? (size_t)r : 0);
        if (first.substr(0, first.find('\n')) != xhdr) fail("another setting wrote " + xcache_path);
        xrefresh();
    }
    auto xappend = [&](const char* kind, uint32_t g, const std::vector<double>& v) {
        if (xfd < 0) return;
        std::string s = std::string(kind) + " " + std::to_string(v.size()) + " " + name_of(g);
        char tb[64];
        for (double x : v) { std::snprintf(tb, sizeof tb, " %a", x); s += tb; }
        s += "\n";
        flock(xfd, LOCK_EX);
        if (write(xfd, s.data(), s.size()) != (ssize_t)s.size()) fail("cannot write " + xcache_path);
        flock(xfd, LOCK_UN);
    };

    auto ensure = [&](std::vector<uint32_t> want) {
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        std::vector<uint32_t> miss;
        for (uint32_t g : want)
            if (!cache.count(g)) miss.push_back(g);
        if (miss.empty()) return;
        if (xfd >= 0) {
            xrefresh();
            std::vector<uint32_t> rest;
            for (uint32_t g : miss) {
                auto it = xP.find(name_of(g));
                if (it != xP.end() && (int)it->second.size() == PROXY) {
                    cache[g] = it->second;
                    cache_append("P", g, it->second);
                    evals++;
                } else {
                    rest.push_back(g);
                }
            }
            miss.swap(rest);
            if (miss.empty()) { std::fflush(cache_fp); return; }
        }
        auto res = batch_score(miss, PROXY, PGENS, 0);
        for (size_t i = 0; i < miss.size(); i++) {
            cache[miss[i]] = res[i];
            cache_append("P", miss[i], res[i]);
            xappend("P", miss[i], res[i]);
        }
        std::fflush(cache_fp);
    };

    auto confirm_fill = [&](std::vector<uint32_t> cm) {
        if (xfd >= 0) {
            xrefresh();
            std::vector<uint32_t> rest;
            for (uint32_t g : cm) {
                auto it = xC.find(name_of(g));
                if (it != xC.end() && (int)it->second.size() == CONFIRM) {
                    cache_conf[g] = it->second;
                    cache_append("C", g, it->second);
                    evals++;
                } else {
                    rest.push_back(g);
                }
            }
            cm.swap(rest);
        }
        if (cm.empty()) { std::fflush(cache_fp); return; }
        bool tail = base.generations == PGENS && PROXY < CONFIRM;
        for (uint32_t g : cm)
            if (!cache.count(g) || (int)cache[g].size() != PROXY) tail = false;
        std::vector<std::vector<double>> cres;
        if (tail) {
            auto t = batch_score(cm, CONFIRM - PROXY, base.generations, PROXY);
            for (size_t i = 0; i < cm.size(); i++) {
                std::vector<double> v = cache[cm[i]];
                v.insert(v.end(), t[i].begin(), t[i].end());
                cres.push_back(v);
            }
        } else {
            cres = batch_score(cm, CONFIRM, base.generations, 0);
        }
        for (size_t i = 0; i < cm.size(); i++) {
            cache_conf[cm[i]] = cres[i];
            cache_append("C", cm[i], cres[i]);
            xappend("C", cm[i], cres[i]);
        }
        std::fflush(cache_fp);
    };

    const double t_start = now();
    std::vector<uint32_t> pool = {0};
    for (int b = 0; b < nb; b++) pool.push_back(1u << b);
    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
    while ((int)pool.size() < NP) {
        uint32_t g = 0;
        for (int b = 0; b < nb; b++)
            if (rng.random() < 0.35) g |= 1u << b;
        pool.push_back(g);
    }
    std::printf("# ga %s | universe %d | generations %d, stop after %d without gain\n", inst.c_str(), nb, GENS, STAG);
    ensure(pool);
    std::stable_sort(pool.begin(), pool.end(), [&](uint32_t a, uint32_t b) {
        double fa = mean_of(cache[a]), fb = mean_of(cache[b]);
        if (fa != fb) return fa > fb;
        return nbits(a) < nbits(b);
    });
    pool.resize(NP);
    std::vector<uint32_t> tree(pool.begin(), pool.end());

    auto restore = [&]() {
        for (int pass = 0; pass < NP; pass++) {
            bool moved = false;
            for (int c = 3; c >= 0; c--) {
                int lead = c;
                int first = c == 0 ? 1 : 4 + 3 * (c - 1);
                int best = -1;
                for (int j = 0; j < 3; j++) {
                    int idx = first + j;
                    if (mean_of(cache[tree[idx]]) > mean_of(cache[tree[lead]]))
                        if (best < 0 || mean_of(cache[tree[idx]]) > mean_of(cache[tree[best]])) best = idx;
                }
                if (best >= 0) { std::swap(tree[lead], tree[best]); moved = true; }
            }
            if (!moved) break;
        }
    };
    restore();

    auto cross_mut = [&](uint32_t a, uint32_t b) {
        uint32_t child = 0;
        for (int k = 0; k < nb; k++) child |= (rng.random() < 0.5 ? a : b) & (1u << k);
        for (int k = 0; k < nb; k++)
            if (rng.random() < PM / nb) child ^= 1u << k;
        return child;
    };

    double best_seen = mean_of(cache[tree[0]]);
    int stag = 0;
    for (int gen = 0; gen < GENS; gen++) {
        std::set<uint32_t> uniq(tree.begin(), tree.end());
        double pmean = 0.0;
        for (int i = 0; i < NP; i++) pmean += mean_of(cache[tree[i]]);
        pmean /= NP;
        std::printf("gen %d | best %.2f [%s] | mean %.2f | unique %zu | evals %ld\n",
                    gen, mean_of(cache[tree[0]]), name_of(tree[0]).c_str(), pmean, uniq.size(), evals);
        if ((int)uniq.size() <= 6) {
            std::vector<uint32_t> fresh;
            for (int r = 0; r < 2; r++) {
                uint32_t g = 0;
                for (int b = 0; b < nb; b++)
                    if (rng.random() < 0.35) g |= 1u << b;
                tree[12 - r] = g;
                fresh.push_back(g);
            }
            ensure(fresh);
            std::printf("  reinject 2\n");
        }
        std::vector<uint32_t> children;
        std::vector<std::pair<int, int>> pairs;
        for (int c = 0; c < 4; c++) {
            int lead = c;
            int first = c == 0 ? 1 : 4 + 3 * (c - 1);
            for (int j = 0; j < 3; j++) {
                children.push_back(cross_mut(tree[lead], tree[first + j]));
                pairs.push_back({lead, first + j});
            }
        }
        ensure(children);
        for (size_t i = 0; i < children.size(); i++) {
            int lead = pairs[i].first, sup = pairs[i].second;
            int wp = mean_of(cache[tree[sup]]) <= mean_of(cache[tree[lead]]) ? sup : lead;
            if (mean_of(cache[children[i]]) > mean_of(cache[tree[wp]])) tree[wp] = children[i];
        }
        restore();
        double cur = mean_of(cache[tree[0]]);
        if (cur > best_seen) { best_seen = cur; stag = 0; }
        else stag++;
        if (stag >= STAG) {
            std::printf("stop: stagnant %d gens\n", stag);
            break;
        }
    }
    {
        double pmean = 0.0;
        for (int i = 0; i < NP; i++) pmean += mean_of(cache[tree[i]]);
        pmean /= NP;
        std::printf("gen end | best %.2f [%s] | mean %.2f | evals %ld\n",
                    mean_of(cache[tree[0]]), name_of(tree[0]).c_str(), pmean, evals);
    }

    std::vector<uint32_t> fin(tree.begin(), tree.end());
    std::sort(fin.begin(), fin.end());
    fin.erase(std::unique(fin.begin(), fin.end()), fin.end());
    std::stable_sort(fin.begin(), fin.end(), [&](uint32_t a, uint32_t b) {
        double fa = mean_of(cache[a]), fb = mean_of(cache[b]);
        if (fa != fb) return fa > fb;
        return nbits(a) < nbits(b);
    });
    if ((int)fin.size() > TOP) fin.resize(TOP);
    std::printf("\nconfirming top-%zu at %d seeds:\n", fin.size(), CONFIRM);
    std::vector<uint32_t> cmiss;
    for (uint32_t g : fin)
        if (!cache_conf.count(g)) cmiss.push_back(g);
    if (!cmiss.empty()) confirm_fill(cmiss);
    int bi = 0;
    for (size_t i = 1; i < fin.size(); i++) {
        double a = mean_of(cache_conf[fin[i]]), b = mean_of(cache_conf[fin[bi]]);
        if (a > b || (a == b && nbits(fin[i]) < nbits(fin[bi]))) bi = (int)i;
    }
    for (size_t i = 0; i < fin.size(); i++)
        std::printf("  %.2f (proxy %.2f) [%s]\n", mean_of(cache_conf[fin[i]]), mean_of(cache[fin[i]]),
                    name_of(fin[i]).c_str());
    std::printf("\nCHAMPION train-%d %.2f | evals %ld | terms: %s\n", CONFIRM, mean_of(cache_conf[fin[bi]]), evals,
                name_of(fin[bi]).c_str());
    std::printf("seconds %.0f\n", now() - t_start);
    std::fclose(cache_fp);
    if (xfd >= 0) close(xfd);
    return 0;
}
