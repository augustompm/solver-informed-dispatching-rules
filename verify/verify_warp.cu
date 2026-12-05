// Checks that the graphics card and the processor give the same prize, bit for bit, for every final rule of the
// given traces on the held-out scenarios.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../engine/gpu.cuh"
#include "../engine/json.hpp"

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: verify_warp <scenarios> <trace.json>...\n"); return 2; }
    const int count = std::atoi(argv[1]);
    long long all = 0, bad = 0;
    for (int a = 2; a < argc; a++) {
        std::ifstream f(argv[a]);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[a]); return 2; }
        std::stringstream b;
        b << f.rdbuf();
        JPtr t = json_parse(b.str());
        const std::string inst = t->at("instance").str;
        SimData sd(load_instance(inst), 3);
        Gpu gpu(sd);
        std::vector<std::string> vocab = BASE_TERMS;
        for (size_t i = 0; i < t->at("vocab_extra").size(); i++) vocab.push_back(t->at("vocab_extra")[i].str);
        const uint64_t mask = term_mask(vocab);
        const JValue& fin = t->at("finals");
        std::vector<NodeP> rules;
        for (size_t i = 0; i < fin.size(); i++) rules.push_back(parse_prefix(fin[i].at("rule").str));
        const std::vector<double> sc = scenarios(sd, count, 1000000);
        const int P = (int)rules.size();
        std::vector<double> dev = gpu.run(pack(rules), sc, count, P, P, {mask});
        std::vector<double> host(dev.size());
        #pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < P; p++) {
            std::vector<double> v = simulate_all(sd, compile(rules[p]), sc, count, mask);
            std::copy(v.begin(), v.end(), host.begin() + (size_t)p * count);
        }
        long long d = 0;
        double worst = 0.0;
        for (size_t k = 0; k < dev.size(); k++)
            if (std::memcmp(&dev[k], &host[k], sizeof(double))) {
                d++;
                worst = std::fmax(worst, std::fabs(dev[k] - host[k]));
            }
        all += (long long)dev.size();
        bad += d;
        std::printf("%s %s | rules %d scenarios %d | %s %lld | largest gap %.3e\n", inst.c_str(), argv[a], P, count,
                    d ? "DIFFER" : "SAME", d, worst);
        std::fflush(stdout);
    }
    std::printf("verify_warp: %d traces, %lld values, %lld differ -> %s\n", argc - 2, all, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
