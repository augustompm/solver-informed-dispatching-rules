// Decodes one published NS-GP rule into its own route with expected durations and writes the route, the states
// of whose decisions the screening of the cells reads.
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../engine/instance.hpp"
#include "../engine/json.hpp"
#include "../engine/tree.hpp"

static double value(const NodeP& nd, const std::map<std::string, double>& terms) {
    if (nd->is_terminal()) return terms.at(nd->label);
    double a = value(nd->children[0], terms);
    double b = value(nd->children[1], terms);
    const std::string& op = nd->label;
    if (op == "+") return a + b;
    if (op == "-") return a - b;
    if (op == "*") return a * b;
    if (op == "/") return protected_div(a, b);
    if (op == "min") return a < b ? a : b;
    if (op == "max") return a > b ? a : b;
    throw std::runtime_error("unknown operator " + op);
}

static double ns(const POI& c, double fin, const Instance& inst, const std::set<int>& visited) {
    double total = 0.0;
    for (int k = 1; k < (int)inst.pois.size(); k++) {
        const POI& nb = inst.pois[k];
        if (nb.id == c.id || visited.count(nb.id)) continue;
        double t = euclidean(c, nb);
        if (t < 1e-10) continue;
        double arrival = fin + t;
        if (arrival > nb.close_time) continue;
        double start = arrival > nb.open_time ? arrival : nb.open_time;
        if (start + nb.duration + euclidean(nb, inst.depot()) > inst.tmax) continue;
        total += nb.score / t;
    }
    return total;
}

static std::map<std::string, double> terms_of(const POI& c, const POI& cur, double t, const Instance& inst,
                                              const std::set<int>& visited, int remaining) {
    double ta = euclidean(cur, c);
    double tc = c.close_time - t;
    double to = c.open_time - t;
    double tr = euclidean(c, inst.depot());
    double tsv = to > ta ? to : ta;
    double tfv = tsv + c.duration;
    std::map<std::string, double> v = {
        {"SCORE", c.score}, {"DUR", c.duration}, {"TO", to}, {"TC", tc}, {"TA", ta}, {"TR", tr}, {"TSV", tsv},
        {"TFV", tfv}, {"SL", tc - ta}, {"RemT", remaining * inst.tmax + (inst.tmax - t)},
    };
    v["NS"] = ns(c, t + tfv, inst, visited);
    return v;
}

static std::vector<std::vector<int>> route_of(const Instance& inst, const NodeP& rule, int m) {
    std::set<int> visited;
    std::vector<std::vector<int>> routes;
    for (int v = 0; v < m; v++) {
        const int remaining = m - v - 1;
        const POI* cur = &inst.depot();
        double t = 0.0;
        std::vector<int> route;
        while (true) {
            const POI* chosen = nullptr;
            double best = -1e308;
            for (int k = 1; k < (int)inst.pois.size(); k++) {
                const POI& p = inst.pois[k];
                if (visited.count(p.id) || !is_feasible(p, *cur, t, inst)) continue;
                double pri = value(rule, terms_of(p, *cur, t, inst, visited, remaining));
                if (pri != pri) pri = -1e308;
                if (pri > best) { best = pri; chosen = &p; }
            }
            if (!chosen) break;
            double arr = t + euclidean(*cur, *chosen);
            t = (arr > chosen->open_time ? arr : chosen->open_time) + chosen->duration;
            cur = chosen;
            visited.insert(chosen->id);
            route.push_back(chosen->id);
        }
        routes.push_back(route);
    }
    return routes;
}

int main(int argc, char** argv) {
    if (argc != 5 || std::string(argv[3]) != "--out") {
        std::fprintf(stderr, "usage: rule_route <inst> <seed> --out route.json\n");
        return 2;
    }
    const std::string inst_name = argv[1], seed = argv[2], out_path = argv[4];
    Instance inst = load_instance(inst_name);
    const std::string path = "results/baseline/nsgp/" + inst_name + "/seed" + seed + ".json";
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 2; }
    std::stringstream buf;
    buf << f.rdbuf();
    const std::string tree = json_parse(buf.str())->at("best_tree").str;
    auto routes = route_of(inst, parse_prefix(tree), 3);

    std::ofstream out(out_path);
    if (!out) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 2; }
    out << "{\"instance\": \"" << inst_name << "\", \"seed\": " << seed << ", \"routes\": [";
    int served = 0;
    for (size_t v = 0; v < routes.size(); v++) {
        out << (v ? ", [" : "[");
        for (size_t i = 0; i < routes[v].size(); i++) out << (i ? ", " : "") << (routes[v][i] - 1);
        served += (int)routes[v].size();
        out << "]";
    }
    out << "]}\n";
    std::printf("%s seed %s: %d customers served\n", inst_name.c_str(), seed.c_str(), served);
    return 0;
}
