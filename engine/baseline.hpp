// Mean test prize of the re-evolved NS-GP baseline for one instance, the reference of every gain in the
// trace files.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

inline std::vector<std::string> csv_fields(const std::string& line) {
    std::vector<std::string> out;
    bool quoted = false;
    std::string cur;
    for (char ch : line) {
        if (ch == '"') quoted = !quoted;
        else if (ch == ',' && !quoted) { out.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    out.push_back(cur);
    return out;
}

inline double baseline_mean(const std::string& inst) {
    const std::string path = "results/baseline/cap2-results.csv";
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(f, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::vector<std::string> cols = csv_fields(line);
    int ci = -1, cv = -1;
    for (int i = 0; i < (int)cols.size(); i++) {
        if (cols[i] == "instance") ci = i;
        if (cols[i] == "baseline_nsgp_mean30") cv = i;
    }
    if (ci < 0 || cv < 0) throw std::runtime_error("columns missing in " + path);
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> p = csv_fields(line);
        if ((int)p.size() > std::max(ci, cv) && p[ci] == inst) return std::strtod(p[cv].c_str(), nullptr);
    }
    throw std::runtime_error("instance " + inst + " not in " + path);
}
