// Checks that every instance is read field by field as the Python implementation read it: name, size, horizon,
// and each customer's position, prize, window and service time.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "../engine/instance.hpp"
#include "hex.hpp"

int main() {
    const char* path = "verify/golden/parser.txt";
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
    std::string line, tag;
    Instance inst;
    size_t next = 0;
    long total = 0, bad = 0;
    int count = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        ss >> tag;
        if (tag == "#") {
            std::string w, name;
            ss >> w >> name;
            inst = load_instance(name);
            next = 0;
            count++;
            continue;
        }
        total++;
        bool ok = true;
        if (tag == "name") {
            std::string want;
            ss >> want;
            ok = inst.name == want;
        } else if (tag == "n") {
            size_t want;
            ss >> want;
            ok = inst.pois.size() == want;
        } else if (tag == "tmax") {
            std::string want;
            ss >> want;
            ok = dhex(inst.tmax) == want;
        } else if (tag == "poi") {
            int id;
            std::string xs, ys, sc, ot, ct, du;
            ss >> id >> xs >> ys >> sc >> ot >> ct >> du;
            const POI& p = inst.pois[next++];
            ok = p.id == id && dhex(p.x) == xs && dhex(p.y) == ys && dhex(p.score) == sc && dhex(p.open_time) == ot
                 && dhex(p.close_time) == ct && dhex(p.duration) == du;
        }
        if (!ok) {
            if (bad < 10) std::printf("MISMATCH %s %s\n", inst.name.c_str(), line.c_str());
            bad++;
        }
    }
    std::printf("verify_parser: %d instances, %ld fields compared, %ld mismatches -> %s\n", count, total, bad,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
