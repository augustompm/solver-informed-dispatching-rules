// Checks that the random number generator repeats, draw for draw, the sequences of Python's random module
// recorded in the reference file.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "../engine/rng.hpp"
#include "hex.hpp"

int main() {
    const char* path = "verify/golden/rng.txt";
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
    Mt19937 rng(0);
    std::string line, tag;
    long total = 0, bad = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        ss >> tag;
        if (tag == "#") {
            std::string w;
            uint64_t seed;
            ss >> w >> seed;
            rng = Mt19937(seed);
            continue;
        }
        total++;
        std::string got, want;
        if (tag == "random" || tag == "mix_random") { ss >> want; got = dhex(rng.random()); }
        else if (tag.rfind("getrandbits_", 0) == 0) { ss >> want; got = std::to_string(rng.getrandbits(std::stoi(tag.substr(12)))); }
        else if (tag == "randint_2_8" || tag == "mix_randint") { ss >> want; got = std::to_string(rng.randint(2, 8)); }
        else if (tag == "choice29") { ss >> want; got = std::to_string(rng.choice_index(29)); }
        else if (tag == "mix_choice") { ss >> want; got = std::to_string(rng.choice_index(61)); }
        else if (tag == "sample1024_7" || tag == "sample50_7") {
            auto s = rng.sample(tag == "sample1024_7" ? 1024 : 50, 7);
            std::string rest;
            std::getline(ss, rest);
            want = rest.substr(1);
            for (size_t i = 0; i < s.size(); i++) got += (i ? " " : "") + std::to_string(s[i]);
        }
        else if (tag == "gauss") { ss >> want; got = dhex(rng.gauss(10.0, 2.0)); }
        else if (tag == "mix_gauss") { ss >> want; got = dhex(rng.gauss(5.0, 1.5)); }
        else { std::fprintf(stderr, "unknown tag %s\n", tag.c_str()); return 2; }
        if (got != want) {
            if (bad < 10) std::printf("MISMATCH %s: got %s want %s\n", tag.c_str(), got.c_str(), want.c_str());
            bad++;
        }
    }
    std::printf("verify_rng: %ld draws compared, %ld mismatches -> %s\n", total, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
