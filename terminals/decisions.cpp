// Replays a route with expected durations and writes one row per decision and feasible candidate: the state, the
// customer the route takes, and the values of the eleven NS-GP terminals and of the given cells.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../engine/json.hpp"
#include "../engine/sim.hpp"

int main(int argc, char** argv) {
    std::string inst, route_path, out_path, cells_arg;
    for (int a = 1; a < argc; a++) {
        std::string s = argv[a];
        if (a + 1 < argc && s == "--route") route_path = argv[++a];
        else if (a + 1 < argc && s == "--out") out_path = argv[++a];
        else if (a + 1 < argc && s == "--cells") cells_arg = argv[++a];
        else if (s[0] != '-' && inst.empty()) inst = s;
        else { std::fprintf(stderr, "unknown argument %s\n", s.c_str()); return 2; }
    }
    if (inst.empty() || route_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: decisions <inst> --route route.json --out table.csv [--cells A,B,...]\n");
        return 2;
    }
    {
        std::istringstream ss(cells_arg);
        std::string lab;
        while (std::getline(ss, lab, ','))
            if (!lab.empty() && term_index(lab) < N_FIXED) {
                std::fprintf(stderr, "not a cell: %s\n", lab.c_str());
                return 2;
            }
    }
    std::vector<std::string> names = BASE_TERMS;
    for (auto& lab : registry().labels) names.push_back(lab);
    const int ncell = registry().table.n;

    Instance instance = load_instance(inst);
    const int n = instance.n_customers();
    std::ifstream rf(route_path);
    if (!rf) { std::fprintf(stderr, "cannot open %s\n", route_path.c_str()); return 2; }
    std::stringstream buf;
    buf << rf.rdbuf();
    JPtr doc = json_parse(buf.str());
    const JValue& routes = doc->at("routes");
    std::vector<std::vector<int>> lanes(routes.size());
    for (size_t v = 0; v < routes.size(); v++)
        for (size_t k = 0; k < routes[v].size(); k++) lanes[v].push_back((int)routes[v][k].as_int());
    const int m = (int)lanes.size();

    SimData sd(instance, m);
    const uint64_t mask = ~0ull >> (64 - N_TERMS);
    std::vector<double> terms(N_TERMS);
    std::vector<char> vis(n, 0), scratch(n, 0);
    const bool* visited = (const bool*)vis.data();
    bool* scratch_b = (bool*)scratch.data();

    std::ofstream out(out_path);
    if (!out) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 2; }
    out << "k,cur,t,remaining,cand,target";
    for (auto& c : names) out << ',' << c;
    out << '\n';
    out.precision(17);

    int k = 0, rows = 0, skipped = 0;
    for (int v = 0; v < m; v++) {
        const int remaining = m - v - 1;
        int cur = 0;
        double t = 0.0;
        for (int ti : lanes[v]) {
            if (ti < 0 || ti >= n || vis[ti]) {
                std::fprintf(stderr, "%s: customer %d is unknown or repeated in %s\n", inst.c_str(), ti, route_path.c_str());
                return 2;
            }
            if (!feasible(ti, cur, t, sd)) {
                skipped++;
                continue;
            }
            k++;
            State st = state(cur, t, sd, visited, mask);
            for (int i = 0; i < n; i++) {
                if (vis[i] || !feasible(i, cur, t, sd)) continue;
                fill(i, cur, t, remaining, sd, visited, mask, st, terms.data(), scratch_b);
                out << k << ',' << cur << ',' << t << ',' << remaining << ',' << (i + 1) << ',' << (i == ti ? 1 : 0);
                for (int j = 0; j < (int)BASE_TERMS.size(); j++) out << ',' << terms[j];
                for (int c = 0; c < ncell; c++) out << ',' << terms[N_FIXED + c];
                out << '\n';
                rows++;
            }
            double arr = t + sd.dist[(size_t)cur * sd.ld + ti + 1];
            t = (arr > sd.open_t[ti] ? arr : sd.open_t[ti]) + sd.durations[ti];
            vis[ti] = 1;
            cur = ti + 1;
        }
    }
    out.close();
    std::printf("%s: %d decisions, %d rows, %d route visits skipped as infeasible\n", inst.c_str(), k, rows, skipped);
    return 0;
}
