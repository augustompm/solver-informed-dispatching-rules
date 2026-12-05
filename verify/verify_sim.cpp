// Checks the processor simulation against the Python implementation: the drawn service times, and the prize of
// each reference rule in each reference scenario, bit for bit.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../engine/sim.hpp"
#include "hex.hpp"

int main() {
    long total = 0, bad = 0;
    double worst = 0.0;
    const uint64_t mask = term_mask(BASE_TERMS);
    {
        const char* path = "verify/golden/sim.txt";
        std::ifstream f(path);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
        std::string line, inst;
        SimData sd;
        Compiled comp;
        std::vector<double> sampled;
        int count = 0;
        while (std::getline(f, line)) {
            if (line.rfind("# case ", 0) == 0) {
                std::istringstream ss(line.substr(7));
                ss >> inst;
                sd = SimData(load_instance(inst), 3);
                sampled.clear();
                count = 0;
            } else if (line.rfind("tree ", 0) == 0) {
                comp = compile(parse_prefix(line.substr(5)));
            } else if (line.rfind("sampled ", 0) == 0) {
                std::istringstream ss(line.substr(8));
                std::string h;
                while (ss >> h) sampled.push_back(hexd(h));
                count++;
            } else if (line.rfind("scores ", 0) == 0) {
                std::vector<double> want;
                std::istringstream ss(line.substr(7));
                std::string h;
                while (ss >> h) want.push_back(hexd(h));
                std::vector<double> got = simulate_all(sd, comp, sampled, count, mask);
                for (int s = 0; s < count; s++) {
                    total++;
                    if (dhex(got[s]) != dhex(want[s])) {
                        worst = std::fmax(worst, std::fabs(got[s] - want[s]));
                        if (bad < 8) std::printf("MISMATCH %s scenario %d: %.17g vs %.17g\n", inst.c_str(), s, got[s], want[s]);
                        bad++;
                    }
                }
            }
        }
    }
    {
        const char* path = "verify/golden/durations.txt";
        std::ifstream f(path);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
        std::string line;
        SimData sd;
        long long seed = 0;
        int s = 0;
        while (std::getline(f, line)) {
            if (line.rfind("# inst ", 0) == 0) {
                std::istringstream ss(line.substr(7));
                std::string name, w;
                ss >> name >> w >> seed;
                sd = SimData(load_instance(name), 3);
                s = 0;
            } else if (line.rfind("dur ", 0) == 0) {
                Mt19937 rng((uint64_t)(seed + s));
                std::istringstream ss(line.substr(4));
                std::string h;
                for (int i = 0; i < sd.n; i++) {
                    ss >> h;
                    double got = sample_duration(sd.durations[i], rng);
                    total++;
                    if (dhex(got) != h) {
                        worst = std::fmax(worst, std::fabs(got - hexd(h)));
                        if (bad < 8) std::printf("MISMATCH duration seed %lld customer %d\n", seed + s, i);
                        bad++;
                    }
                }
                s++;
            }
        }
    }
    std::printf("verify_sim: %ld values compared, %ld mismatches, largest gap %.3g -> %s\n", total, bad, worst,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
