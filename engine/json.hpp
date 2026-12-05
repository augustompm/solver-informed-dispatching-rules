// Small JSON reader for routes and rule files, and the writer of the trace files, with numbers printed as
// Python prints them.
#pragma once
#include <cctype>
#include <charconv>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct JValue;
using JPtr = std::shared_ptr<JValue>;

struct JValue {
    std::map<std::string, JPtr> obj;
    std::vector<JPtr> arr;
    std::string str;
    double num = 0.0;

    const JValue& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("json key missing: " + k);
        return *it->second;
    }
    const JValue& operator[](size_t i) const { return *arr.at(i); }
    size_t size() const { return arr.size(); }
    long long as_int() const { return (long long)num; }
};

struct JParser {
    const std::string& s;
    size_t p = 0;
    explicit JParser(const std::string& text) : s(text) {}

    void ws() { while (p < s.size() && std::isspace((unsigned char)s[p])) p++; }
    char peek() {
        ws();
        if (p >= s.size()) throw std::runtime_error("json ends early");
        return s[p];
    }
    void expect(const char* word) {
        for (const char* c = word; *c; c++)
            if (s[p++] != *c) throw std::runtime_error(std::string("json word expected: ") + word);
    }

    JPtr parse() {
        char c = peek();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return text();
        auto v = std::make_shared<JValue>();
        if (c == 't') { expect("true"); v->num = 1.0; return v; }
        if (c == 'f') { expect("false"); return v; }
        if (c == 'n') { expect("null"); return v; }
        return number();
    }
    JPtr object() {
        auto v = std::make_shared<JValue>();
        p++;
        if (peek() == '}') { p++; return v; }
        while (true) {
            JPtr k = text();
            if (peek() != ':') throw std::runtime_error("json ':' expected");
            p++;
            v->obj[k->str] = parse();
            char c = peek();
            p++;
            if (c == '}') return v;
            if (c != ',') throw std::runtime_error("json ',' expected in object");
        }
    }
    JPtr array() {
        auto v = std::make_shared<JValue>();
        p++;
        if (peek() == ']') { p++; return v; }
        while (true) {
            v->arr.push_back(parse());
            char c = peek();
            p++;
            if (c == ']') return v;
            if (c != ',') throw std::runtime_error("json ',' expected in array");
        }
    }
    JPtr text() {
        if (peek() != '"') throw std::runtime_error("json string expected");
        p++;
        auto v = std::make_shared<JValue>();
        while (s[p] != '"') {
            if (s[p] == '\\') {
                p++;
                char c = s[p++];
                if (c == 'n') v->str += '\n';
                else if (c == 't') v->str += '\t';
                else if (c == '"' || c == '\\' || c == '/') v->str += c;
                else throw std::runtime_error("json escape not supported");
            } else {
                v->str += s[p++];
            }
        }
        p++;
        return v;
    }
    JPtr number() {
        size_t start = p;
        while (p < s.size() && (std::isdigit((unsigned char)s[p]) || s[p] == '-' || s[p] == '+'
                                || s[p] == '.' || s[p] == 'e' || s[p] == 'E')) p++;
        if (p == start) throw std::runtime_error("json value expected");
        auto v = std::make_shared<JValue>();
        v->num = std::strtod(s.substr(start, p - start).c_str(), nullptr);
        return v;
    }
};

inline JPtr json_parse(const std::string& text) {
    JParser jp(text);
    return jp.parse();
}

inline double round_half_even(double x, int k) {
    double m = std::pow(10.0, k);
    double v = x * m;
    double f = std::floor(v);
    double d = v - f;
    double r;
    if (d > 0.5) r = f + 1;
    else if (d < 0.5) r = f;
    else r = std::fmod(f, 2.0) == 0.0 ? f : f + 1;
    return r / m;
}

inline std::string jnum(double x) {
    if (x == (long long)x && std::abs(x) < 1e15) return std::to_string((long long)x) + ".0";
    char buf[32];
    auto r = std::to_chars(buf, buf + sizeof buf, x);
    return std::string(buf, r.ptr);
}

inline std::string jint(long long v) { return std::to_string(v); }

inline std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o + "\"";
}

inline std::string jlist(const std::vector<std::string>& parts) {
    std::string o = "[";
    for (size_t i = 0; i < parts.size(); i++) o += (i ? ", " : "") + parts[i];
    return o + "]";
}

inline std::string jstrlist(const std::vector<std::string>& v) {
    std::vector<std::string> p;
    for (auto& s : v) p.push_back(jstr(s));
    return jlist(p);
}
