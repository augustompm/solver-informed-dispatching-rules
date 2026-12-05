"""Screens the grammar cells of one instance on the decisions of its thirty baseline rules, without solver or evolution.
Drops constant cells, duplicates, cells that order the candidates as a baseline terminal does, and near copies."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from grammar import BASE, cells

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELTA = 0.05
SEED = 20261021
RULES = 30
BATCH = 16


def run(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stderr}")


def table(inst, route, batch, tmp):
    out = os.path.join(tmp, f"{os.path.basename(route)}_{batch[0]}.csv")
    run(["bin/decisions", inst, "--route", route, "--cells", ",".join(batch), "--out", out])
    df = pd.read_csv(out, usecols=["k", "cand"] + list(BASE) + batch)
    os.remove(out)
    return df


def distance(X):
    n = X.shape[0]
    G = X.T @ X
    sq = np.diag(G)
    D1 = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0))
    Y = 1.0 - X
    D2 = np.sqrt(np.maximum(sq[:, None] + (Y * Y).sum(axis=0)[None, :] - 2 * (X.T @ Y), 0.0))
    D = np.minimum(D1, D2) / np.sqrt(n)
    np.fill_diagonal(D, 0.0)
    return D


def main():
    inst = sys.argv[1]
    out = os.path.join(ROOT, "results", "screen", inst)
    os.makedirs(os.path.join(out, "routes"), exist_ok=True)
    names = cells()
    routes = [os.path.join(out, "routes", f"seed{s}.json") for s in range(RULES)]
    for s, r in enumerate(routes):
        run(["bin/rule_route", inst, str(s), "--out", r])
    route_sha = hashlib.sha256(b"".join(open(r, "rb").read() for r in routes)).hexdigest()[:16]

    batches = [names[i:i + BATCH] for i in range(0, len(names), BATCH)]
    cols, keys = {}, None
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(os.cpu_count()) as ex:
        for b in batches:
            parts = []
            for i, df in enumerate(ex.map(table, [inst] * RULES, routes, [b] * RULES, [tmp] * RULES)):
                df["dec"] = i * 1000 + df["k"]
                parts.append(df)
            D = pd.concat(parts, ignore_index=True)
            kc = D[["dec", "cand"]].to_numpy()
            if keys is None:
                keys, base = kc, D[["dec"] + list(BASE)].copy()
            elif not np.array_equal(keys, kc):
                sys.exit("decision rows differ between batches")
            for c in b:
                cols[c] = D[c].to_numpy(dtype=float)
    dec = pd.Series(keys[:, 0])
    size = dec.map(dec.value_counts()).to_numpy()

    def flat(v):
        g = pd.Series(v).groupby(dec)
        return bool(((g.max() - g.min()).to_numpy() == 0).all())

    def ranks(v):
        r = pd.Series(v).groupby(dec).rank(method="average").to_numpy()
        return np.where(size > 1, (r - 1) / np.maximum(size - 1, 1), 0.5).astype(np.float32)

    dropped, alive, seen, distinct = [], [], {}, {}
    for c in names:
        v = cols[c]
        g = pd.Series(v).groupby(dec)
        distinct[c] = float((g.nunique() / g.size()).mean())
        h = hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest()
        if flat(v):
            dropped.append((c, "constant within every decision", ""))
        elif h in seen:
            dropped.append((c, "equal at every row to", seen[h]))
        else:
            seen[h] = c
            alive.append(c)
    varying = [b for b in BASE if not flat(base[b].to_numpy(dtype=float))]
    X = np.column_stack([ranks(base[b].to_numpy(dtype=float)) for b in varying] + [ranks(cols[c]) for c in alive])
    D = distance(X.astype(np.float64))
    nb = len(varying)
    keep = []
    for j, c in enumerate(alive):
        d = D[nb + j, :nb]
        b = int(np.argmin(d))
        if d[b] < DELTA:
            dropped.append((c, "same ordering as a base terminal", f"{varying[b]} ({d[b]:.4f})"))
        else:
            keep.append(j)
    kept = [alive[j] for j in keep]
    sub = D[np.ix_([nb + j for j in keep], [nb + j for j in keep])]
    labels = fcluster(linkage(squareform(sub, checks=False), method="complete"), t=DELTA, criterion="distance") \
        if len(kept) > 1 else np.ones(len(kept), dtype=int)
    order = {c: i for i, c in enumerate(names)}
    groups = {}
    for c, l in zip(kept, labels):
        groups.setdefault(int(l), []).append(c)
    rng = np.random.default_rng(SEED)
    survivors = []
    for members in sorted(groups.values(), key=lambda m: min(order[x] for x in m)):
        members = sorted(members, key=lambda x: order[x])
        top = max(members, key=lambda x: (distinct[x], -order[x]))
        others = [x for x in members if x != top]
        chosen = [top] + ([others[int(rng.integers(len(others)))]] if others else [])
        dropped += [(x, "same ordering as a kept cell of its group", top) for x in members if x not in chosen]
        survivors += chosen
    survivors.sort(key=lambda x: order[x])

    with open(os.path.join(out, "survivors.txt"), "w") as f:
        f.write("\n".join(survivors) + "\n")
    pd.DataFrame(dropped, columns=["cell", "reason", "ref"]).to_csv(os.path.join(out, "dropped.csv"), index=False)
    reasons = [d[1] for d in dropped]
    summary = {"inst": inst, "cells": len(names), "decisions": int(dec.nunique()), "rows": len(dec),
               "constant": reasons.count("constant within every decision"),
               "equal": reasons.count("equal at every row to"),
               "same_as_base": reasons.count("same ordering as a base terminal"),
               "grouped_out": reasons.count("same ordering as a kept cell of its group"),
               "groups": len(groups), "survivors": len(survivors), "delta": DELTA, "seed": SEED,
               "routes_sha256_16": route_sha,
               "survivors_sha256_16": hashlib.sha256("\n".join(survivors).encode()).hexdigest()[:16],
               "base_terminals_compared": varying}
    json.dump(summary, open(os.path.join(out, "screen.json"), "w"), indent=1)
    print(f"{inst}: {len(names)} cells, {summary['decisions']} decisions, {len(survivors)} survivors")


if __name__ == "__main__":
    main()
