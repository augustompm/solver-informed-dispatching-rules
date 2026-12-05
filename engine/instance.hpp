// Reads a Solomon or Cordeau instance of the team orienteering problem with time windows: depot, customers,
// prizes, windows, service times and the horizon.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct POI {
    int id;
    double x, y, score, open_time, close_time, duration;
};

struct Instance {
    std::string name;
    std::vector<POI> pois;
    double tmax;
    const POI& depot() const { return pois[0]; }
    int n_customers() const { return (int)pois.size() - 1; }
};

inline double euclidean(const POI& a, const POI& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

inline bool is_int(const std::string& tok) {
    size_t p = tok.find_first_not_of('-');
    std::string t = p == std::string::npos ? "" : tok.substr(p);
    return !t.empty() && std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; });
}

inline std::vector<std::string> words(const std::string& s) {
    std::istringstream ss(s);
    std::vector<std::string> out;
    std::string w;
    while (ss >> w) out.push_back(w);
    return out;
}

inline std::ifstream open_or_fail(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    return f;
}

inline Instance parse_solomon(const std::string& path) {
    std::ifstream f = open_or_fail(path);
    std::vector<std::string> lines;
    std::string ln;
    while (std::getline(f, ln)) {
        size_t a = ln.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        size_t b = ln.find_last_not_of(" \t\r\n");
        lines.push_back(ln.substr(a, b - a + 1));
    }
    Instance inst;
    inst.name = lines[0];
    std::transform(inst.name.begin(), inst.name.end(), inst.name.begin(), ::tolower);
    size_t head = 0;
    for (size_t i = 0; i < lines.size(); i++) {
        std::string up = lines[i];
        std::transform(up.begin(), up.end(), up.begin(), ::toupper);
        if (up.find("CUST") != std::string::npos) { head = i; break; }
    }
    for (size_t i = head + 1; i < lines.size(); i++) {
        auto p = words(lines[i]);
        if (p.size() < 7 || !is_int(p[0])) continue;
        POI q;
        q.id = std::stoi(p[0]);
        q.x = std::strtod(p[1].c_str(), nullptr);
        q.y = std::strtod(p[2].c_str(), nullptr);
        double demand = std::strtod(p[3].c_str(), nullptr);
        q.open_time = std::strtod(p[4].c_str(), nullptr);
        q.close_time = std::strtod(p[5].c_str(), nullptr);
        q.duration = std::strtod(p[6].c_str(), nullptr);
        q.score = q.id == 0 ? 0.0 : demand;
        inst.pois.push_back(q);
    }
    std::sort(inst.pois.begin(), inst.pois.end(), [](const POI& a, const POI& b) { return a.id < b.id; });
    inst.tmax = inst.pois[0].close_time;
    return inst;
}

inline Instance parse_cordeau(const std::string& path, const std::string& name) {
    std::ifstream f = open_or_fail(path);
    Instance inst;
    inst.name = name;
    std::string ln;
    while (std::getline(f, ln)) {
        auto p = words(ln);
        if (p.size() < 9 || !is_int(p[0])) continue;
        int id = std::stoi(p[0]);
        if (id < 0) continue;
        POI q;
        q.id = id;
        q.x = std::strtod(p[1].c_str(), nullptr);
        q.y = std::strtod(p[2].c_str(), nullptr);
        q.duration = std::strtod(p[3].c_str(), nullptr);
        q.score = id == 0 ? 0.0 : std::strtod(p[4].c_str(), nullptr);
        q.open_time = std::strtod(p[p.size() - 2].c_str(), nullptr);
        q.close_time = std::strtod(p[p.size() - 1].c_str(), nullptr);
        inst.pois.push_back(q);
    }
    std::sort(inst.pois.begin(), inst.pois.end(), [](const POI& a, const POI& b) { return a.id < b.id; });
    inst.tmax = inst.pois[0].close_time;
    return inst;
}

inline Instance load_instance(const std::string& name) {
    if (name.rfind("pr", 0) == 0) return parse_cordeau("instances/cordeau/" + name + ".txt", name);
    return parse_solomon("instances/solomon/" + name + ".txt");
}

inline bool is_feasible(const POI& c, const POI& cur, double t, const Instance& inst) {
    if (c.id == 0 || c.id == cur.id) return false;
    double arrival = t + euclidean(cur, c);
    if (arrival > c.close_time) return false;
    double start = std::max(arrival, c.open_time);
    return start + c.duration + euclidean(c, inst.depot()) <= inst.tmax;
}
