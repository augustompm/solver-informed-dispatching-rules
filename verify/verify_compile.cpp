// Checks that rules written in prefix form are read back unchanged and compile into the same postfix program as
// in the reference file.
#include <cstdio>
#include <fstream>
#include <string>
#include "../engine/vocab.hpp"

int main() {
    const char* path = "verify/golden/compile.txt";
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
    std::string line, tree;
    long trees = 0, bad = 0;
    Compiled c;
    while (std::getline(f, line)) {
        if (line.rfind("tree ", 0) == 0) {
            tree = line.substr(5);
            NodeP t = parse_prefix(tree);
            if (to_prefix(t) != tree) {
                std::printf("MISMATCH read back: %s\n", tree.c_str());
                bad++;
            }
            c = compile(t);
            trees++;
        } else if (line.rfind("ops ", 0) == 0) {
            std::string got;
            for (size_t i = 0; i < c.ops.size(); i++) got += (i ? " " : "") + std::to_string(c.ops[i]);
            if (got != line.substr(4)) {
                if (bad < 5) std::printf("MISMATCH ops: %s\n", tree.c_str());
                bad++;
            }
        } else if (line.rfind("args ", 0) == 0) {
            std::string got;
            for (size_t i = 0; i < c.args.size(); i++)
                got += (i ? " " : "") + std::to_string(c.args[i][0]) + " " + std::to_string(c.args[i][1]);
            if (got != line.substr(5)) {
                if (bad < 5) std::printf("MISMATCH args: %s\n", tree.c_str());
                bad++;
            }
        }
    }
    std::printf("verify_compile: %ld trees compared, %ld mismatches -> %s\n", trees, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
