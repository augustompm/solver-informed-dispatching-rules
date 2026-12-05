"""Ranks the screened cells of one instance where a baseline rule departs from the reference route, and from the reference set,
by how often each cell sides with the solver, and splits each ranking by redundancy with the baseline into two candidate lists."""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from grammar import BASE, STATE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = 30
BATCH = 16
FLOOR = 300
SPLIT = 0.90
TOP = 16
SIZE = 27
Z = 1.959964
FAMILY = re.compile(r"^R([a-z]+)\.K(\d)(\.s)?\.([a-z]+)$")


def parse(expr):
    toks = expr.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def node():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t != "(":
            return t
        op = toks[pos]
        pos += 1
        kids = []
        while toks[pos] != ")":
            kids.append(node())
        pos += 1
        return (op, *kids)

    tree = node()
    if pos != len(toks):
        sys.exit(f"trailing tokens in {expr}")
    return tree


def value(tree, cols):
    if isinstance(tree, str):
        return cols[tree]
    op, a, b = tree
    x, y = value(a, cols), value(b, cols)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "/":
        small = np.abs(y) < 1e-10
        return np.where(small, 1.0, x / np.where(small, 1.0, y))
    if op == "min":
        return np.where(x < y, x, y)
    if op == "max":
        return np.where(x > y, x, y)
    sys.exit(f"unknown operator {op}")


def table(inst, route, batch, tmp):
    fd, out = tempfile.mkstemp(suffix=".csv", dir=tmp)
    os.close(fd)
    cmd = ["bin/decisions", inst, "--route", route, "--out", out] + (["--cells", ",".join(batch)] if batch else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stderr}")
    D = pd.read_csv(out)
    os.remove(out)
    return D


def picks(tree, D):
    out = {}
    for k, g in D.groupby("k", sort=True):
        v = value(tree, {c: g[c].to_numpy(dtype=float) for c in BASE})
        out[int(k)] = int(g["cand"].to_numpy()[int(np.argmax(v))])
    return out


def targets(D):
    return {int(k): int(g.loc[g.target == 1, "cand"].iloc[0]) for k, g in D.groupby("k") if (g.target == 1).any()}


def state(g):
    return (int(g.cur.iloc[0]), round(float(g.t.iloc[0]), 3), round(float(g.remaining.iloc[0]), 3),
            tuple(sorted(int(c) for c in g.cand)))


def replay(tables, trees, unique):
    out, seen = [], set()
    for route, D in tables:
        sol = targets(D)
        if unique:
            again = set()
            for k, g in D.groupby("k"):
                key = state(g)
                if key in seen:
                    again.add(int(k))
                seen.add(key)
            sol = {k: s for k, s in sol.items() if k not in again}
        pairs = [(k, s, pk[k]) for pk in (picks(t, D) for t in trees) for k, s in sol.items() if pk[k] != s]
        if pairs:
            pos = {(int(k), int(c)): i for i, (k, c) in enumerate(zip(D.k, D.cand))}
            out.append((route, D, [pos[(k, s)] for k, s, _ in pairs], [pos[(k, b)] for k, _, b in pairs]))
    return out


def tables(ex, inst, route, batches, tmp):
    return ex.map(lambda b: table(inst, route, b, tmp), batches)


def score(inst, cells, routes, ex, tmp):
    sides = {c: ([np.zeros(0)], [np.zeros(0)]) for c in cells}
    base = {t: [np.zeros(0)] for t in BASE}
    batches = [cells[i:i + BATCH] for i in range(0, len(cells), BATCH)]
    for route, D, rs, rb in routes:
        for t in BASE:
            v = D[t].to_numpy(dtype=float)
            base[t].append(np.sign(v[rs] - v[rb]))
    for batch, got in zip(batches, zip(*[tables(ex, inst, r[0], batches, tmp) for r in routes])):
        for (route, D, rs, rb), T in zip(routes, got):
            if not np.array_equal(T[["k", "cand"]].to_numpy(), D[["k", "cand"]].to_numpy()):
                sys.exit(f"decision rows of {route} differ between tables")
            for c in batch:
                v = T[c].to_numpy(dtype=float)
                sides[c][0].append(v[rs])
                sides[c][1].append(v[rb])
    base = {t: np.concatenate(v) for t, v in base.items()}
    total = sum(len(rs) for _, _, rs, _ in routes)
    rows = []
    for c in cells:
        vs, vb = np.concatenate(sides[c][0]), np.concatenate(sides[c][1])
        win, loss = int((vs > vb).sum()), int((vs < vb).sum())
        n = win + loss
        f = win / n if n else 0.5
        dc = np.sign(vs - vb)
        mc = dc != 0
        red, near = 0.0, "-"
        if mc.sum() > 0:
            for t in BASE:
                a = float(((dc == base[t]) & mc).sum() / mc.sum())
                o = float(((dc == -base[t]) & mc).sum() / mc.sum())
                if max(a, o) > red:
                    red, near = max(a, o), t
        rows.append((c, f, abs(2 * f - 1), n, total - n, max(win, loss), red, near))
    return pd.DataFrame(rows, columns=["cell", "f", "power", "pairs", "ties", "win", "redundancy", "nearest"]), total


def wilson(win, n):
    p = win / n
    d = 1 + Z * Z / n
    c = p + Z * Z / (2 * n)
    r = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return max(0.0, 2 * ((c - r) / d) - 1)


def ranked(T):
    T = T.copy()
    T["wilson"] = [wilson(w, n) for w, n in zip(T.win, T.pairs)]
    return T.sort_values(["wilson", "cell"], ascending=[False, True]).reset_index(drop=True)


def family(cell):
    m = FAMILY.match(cell)
    return (m.group(1), bool(m.group(3)), m.group(4)) if m else None


def build(R):
    top = list(R.cell[:TOP])
    fams = []
    for c in top:
        if family(c) is not None and family(c) not in fams:
            fams.append(family(c))
    power = dict(zip(R.cell, R.wilson))
    more = sorted((c for c in R.cell if c not in top and family(c) in fams and power[c] > 0), key=lambda c: (-power[c], c))
    return top + more[:SIZE - TOP] + list(STATE)


def lists(inst, name, T):
    adm = T[T.pairs >= FLOOR]
    low = build(ranked(adm[adm.redundancy < SPLIT]))
    high = build(ranked(adm[adm.redundancy >= SPLIT]))
    R = ranked(adm)
    R["rank"] = range(1, len(R) + 1)
    R["in_L"] = [c in set(low) for c in R.cell]
    R["in_Lbar"] = [c in set(high) for c in R.cell]
    out = os.path.join(ROOT, "results", "lists")
    R[["cell", "f", "pairs", "wilson", "redundancy", "nearest", "rank", "in_L", "in_Lbar"]].to_csv(
        os.path.join(out, f"{inst}_{name}.csv"), index=False)
    for suffix, L in (("L", low), ("Lbar", high)):
        with open(os.path.join(out, f"{inst}_{name}_{suffix}.txt"), "w") as f:
            f.write("\n".join(L) + "\n")
    print(f"{inst} {name}: {len(adm)} admissible cells, lists of {len(low)} and {len(high)}")


def main():
    inst = sys.argv[1]
    res = os.path.join(ROOT, "results")
    for d in ("rank", "lists"):
        os.makedirs(os.path.join(res, d), exist_ok=True)
    cells = [ln.strip() for ln in open(os.path.join(res, "screen", inst, "survivors.txt")) if ln.strip()]
    trees = [parse(json.load(open(os.path.join(res, "baseline", "nsgp", inst, f"seed{s}.json")))["best_tree"])
             for s in range(RULES)]
    gap = pd.read_csv(os.path.join(res, "reference", "reference_gap.csv"))
    solver = gap.loc[gap.instance == inst, "solver"].iloc[0]
    route = os.path.join(res, "reference", "routes", f"{inst}_cuopt_route_900.json") if solver == "cuopt" \
        else os.path.join(res, "reference", "routes_pyvrp", f"{inst}_pyvrp_route.json")
    refset = [os.path.join(ROOT, r["path"]) for r in json.load(open(os.path.join(res, "refset", inst, "manifest.json")))["routes"]]
    own = [os.path.join(res, "screen", inst, "routes", f"seed{s}.json") for s in range(RULES)]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(os.cpu_count()) as ex:
        load = lambda paths: list(zip(paths, ex.map(lambda p: table(inst, p, [], tmp), paths)))
        bad = 0
        for s, (_, D) in enumerate(load(own)):
            got = picks(trees[s], D)
            bad += sum(got[k] != c for k, c in targets(D).items())
        if bad:
            sys.exit(f"{bad} decisions of the baseline rules differ from the simulator")
        for name, paths, unique in (("route", [route], False), ("set", refset, True)):
            T, total = score(inst, cells, replay(load(paths), trees, unique), ex, tmp)
            T.sort_values(["power", "cell"], ascending=[False, True])[["cell", "f", "power", "pairs", "ties"]].to_csv(
                os.path.join(res, "rank", f"{inst}_{name}.csv"), index=False)
            print(f"{inst} {name}: {len(paths)} routes, {total} disagreement pairs, {len(cells)} cells")
            lists(inst, name, T)


if __name__ == "__main__":
    main()
