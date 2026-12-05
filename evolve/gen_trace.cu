// Evolves dispatching rules for one instance with the GP of NS-GP, one run per seed, on the eleven terminals of
// NS-GP plus the given ones, and writes each run's training trace and the held-out score of its best rule.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "../engine/baseline.hpp"
#include "../engine/gp.hpp"
#include "../engine/gpu.cuh"
#include "../engine/json.hpp"

static constexpr long long TEST_SEED = 1000000;
static constexpr int N_TEST = 500;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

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

static std::vector<std::string> extras(const NodeP& rule) {
    std::set<std::string> base(BASE_TERMS.begin(), BASE_TERMS.end()), ops(FUNCTIONS.begin(), FUNCTIONS.end());
    std::string t;
    for (char c : to_prefix(rule)) t += (c == '(' || c == ')') ? ' ' : c;
    std::istringstream ss(t);
    std::set<std::string> toks;
    std::string w;
    while (ss >> w) toks.insert(w);
    std::vector<std::string> out;
    for (auto& x : toks)
        if (!ops.count(x) && !base.count(x)) out.push_back(x);
    return out;
}

int main(int argc, char** argv) {
    std::string inst, terms_arg, out_path;
    int seeds = 30, seed0 = 0;
    Gp g;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 < argc && a == "--terms") terms_arg = argv[++i];
        else if (i + 1 < argc && a == "--out") out_path = argv[++i];
        else if (i + 1 < argc && a == "--seeds") seeds = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--seed0") seed0 = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--pop") g.population = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--gens") g.generations = std::atoi(argv[++i]);
        else if (a[0] != '-' && inst.empty()) inst = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (inst.empty() || terms_arg.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: gen_trace <inst> --terms A,B|none --out trace.json [--seeds 30] [--seed0 0] "
                             "[--pop 1024] [--gens 51]\n");
        return 2;
    }
    std::vector<std::string> extra = terms_arg == "none" ? std::vector<std::string>{} : split(terms_arg);
    g.terms = BASE_TERMS;
    for (auto& t : extra) g.terms.push_back(t);
    const uint64_t mask = term_mask(g.terms);

    SimData sd(load_instance(inst), 3);
    Gpu gpu(sd);
    const double base_mean = baseline_mean(inst);
    const std::vector<double> test = scenarios(sd, N_TEST, TEST_SEED);
    const int ps = g.population, T = g.scenarios;
    const double t0 = now();
    std::vector<Mt19937> rngs;
    for (int s = 0; s < seeds; s++) rngs.emplace_back((uint64_t)(s + seed0));
    std::vector<std::vector<NodeP>> pops(seeds);
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < seeds; s++) pops[s] = ramped(g, rngs[s]);
    std::vector<std::vector<std::string>> trace(seeds);

    auto fitness = [&](int gen) {
        std::vector<NodeP> all;
        for (auto& pop : pops)
            for (auto& t : pop) all.push_back(t);
        std::vector<double> grouped((size_t)seeds * T * sd.n);
        for (int s = 0; s < seeds; s++) {
            std::vector<double> one = scenarios(sd, T, (long long)(s + seed0) * 10000 + gen);
            std::copy(one.begin(), one.end(), grouped.begin() + (size_t)s * T * sd.n);
        }
        std::vector<double> out = gpu.run(pack(all), grouped, T, ps, (int)all.size(), {mask});
        std::vector<std::vector<double>> fit(seeds, std::vector<double>(ps));
        for (int s = 0; s < seeds; s++)
            for (int p = 0; p < ps; p++) {
                double acc = 0.0;
                for (int t = 0; t < T; t++) acc += out[((size_t)s * ps + p) * T + t];
                fit[s][p] = acc / T;
            }
        return fit;
    };
    auto best_of = [&](const std::vector<double>& f) {
        int b = 0;
        for (int p = 1; p < ps; p++)
            if (f[p] > f[b]) b = p;
        return b;
    };

    for (int gen = 0; gen < g.generations; gen++) {
        auto f = fitness(gen);
        for (int s = 0; s < seeds; s++) {
            NodeP rule = pops[s][best_of(f[s])];
            trace[s].push_back("{" + jstr("g") + ": " + jint(gen) + ", " +
                               jstr("fit") + ": " + jnum(round_half_even(f[s][best_of(f[s])], 1)) + ", " +
                               jstr("sz") + ": " + jint(tree_size(rule)) + ", " +
                               jstr("ex") + ": " + jstrlist(extras(rule)) + "}");
        }
        if (gen < g.generations - 1) {
            #pragma omp parallel for schedule(dynamic)
            for (int s = 0; s < seeds; s++) pops[s] = step(pops[s], f[s], rngs[s], g);
        }
    }
    auto ff = fitness(g.generations);
    std::vector<NodeP> best(seeds);
    for (int s = 0; s < seeds; s++) best[s] = pops[s][best_of(ff[s])];
    std::vector<double> ts = gpu.run(pack(best), test, N_TEST, seeds, seeds, {mask});

    std::vector<double> gains;
    std::vector<std::string> finals;
    for (int s = 0; s < seeds; s++) {
        double got = 0.0;
        for (int t = 0; t < N_TEST; t++) got += ts[(size_t)s * N_TEST + t];
        got /= N_TEST;
        double gain = 100.0 * (got - base_mean) / base_mean;
        gains.push_back(gain);
        finals.push_back("{" + jstr("seed") + ": " + jint(s) + ", " +
                         jstr("gain") + ": " + jnum(round_half_even(gain, 2)) + ", " +
                         jstr("test") + ": " + jnum(round_half_even(got, 4)) + ", " +
                         jstr("sz") + ": " + jint(tree_size(best[s])) + ", " +
                         jstr("ex") + ": " + jstrlist(extras(best[s])) + ", " +
                         jstr("rule") + ": " + jstr(to_prefix(best[s])) + "}");
    }
    double mean = 0.0, top = gains[0];
    int pos = 0;
    for (double x : gains) { mean += x; if (x > 0) pos++; if (x > top) top = x; }
    mean /= gains.size();
    double var = 0.0;
    for (double x : gains) var += (x - mean) * (x - mean);
    double sd_gain = gains.size() > 1 ? std::sqrt(var / (gains.size() - 1)) : 0.0;

    std::vector<std::string> runs;
    for (auto& tl : trace) runs.push_back(jlist(tl));
    std::ofstream o(out_path);
    if (!o) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 2; }
    o << "{" << jstr("instance") << ": " << jstr(inst) << ", "
      << jstr("vocab_extra") << ": " << jstrlist(extra) << ", "
      << jstr("mean_gain") << ": " << jnum(round_half_even(mean, 2)) << ", "
      << jstr("std") << ": " << jnum(round_half_even(sd_gain, 2)) << ", "
      << jstr("seeds_positive") << ": " << jstr(std::to_string(pos) + "/" + std::to_string(gains.size())) << ", "
      << jstr("best_seed_gain") << ": " << jnum(round_half_even(top, 2)) << ", "
      << jstr("population") << ": " << g.population << ", "
      << jstr("generations") << ": " << g.generations << ", "
      << jstr("finals") << ": " << jlist(finals) << ", "
      << jstr("trace") << ": " << jlist(runs) << "}";
    o.close();
    std::printf("%s: mean gain %+.2f %% over %d seeds (std %.2f, %d positive), best %+.2f, %.1f s\n", inst.c_str(),
                mean, seeds, sd_gain, pos, top, now() - t0);
    return 0;
}
