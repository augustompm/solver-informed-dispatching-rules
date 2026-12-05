// Checks that the genetic programming repeats the Python implementation on one instance: the initial population,
// the fitness of every rule in each generation, and the populations bred from them.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../engine/gp.hpp"
#include "../engine/sim.hpp"
#include "hex.hpp"

int main() {
    const char* path = "verify/golden/gp.txt";
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
    SimData sd(load_instance("c101"), 3);
    Gp g;
    g.terms = BASE_TERMS;
    const uint64_t mask = term_mask(g.terms);
    Mt19937 rng(0);
    std::vector<NodeP> pop = ramped(g, rng);
    std::vector<double> fits;
    size_t next = 0;
    long total = 0, bad = 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line[0] == 'p' && line.size() > 3 && line[2] == ' ') {
            const std::string want = line.substr(3);
            total++;
            if (next >= pop.size() || to_prefix(pop[next]) != want) {
                if (bad < 5) std::printf("MISMATCH rule %zu: want %s\n", next, want.c_str());
                bad++;
            }
            next++;
        } else if (line.rfind("sampled ", 0) == 0) {
            std::istringstream ss(line.substr(8));
            int gen;
            ss >> gen;
            std::vector<double> sampled;
            std::string h;
            while (ss >> h) sampled.push_back(hexd(h));
            fits.assign(pop.size(), 0.0);
            for (size_t p = 0; p < pop.size(); p++) fits[p] = simulate_all(sd, compile(pop[p]), sampled, 1, mask)[0];
        } else if (line.rfind("fits ", 0) == 0) {
            std::istringstream ss(line.substr(5));
            int gen;
            ss >> gen;
            std::string h;
            size_t idx = 0;
            while (ss >> h) {
                total++;
                if (idx >= fits.size() || dhex(fits[idx]) != h) {
                    if (bad < 5) std::printf("MISMATCH fitness generation %d rule %zu\n", gen, idx);
                    bad++;
                }
                idx++;
            }
            if (gen < 2) {
                pop = step(pop, fits, rng, g);
                next = 0;
            }
        }
    }
    std::printf("verify_gp: %ld items compared, %ld mismatches -> %s\n", total, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
