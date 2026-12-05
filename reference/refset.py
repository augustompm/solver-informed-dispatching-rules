"""Builds the reference set of one instance: its two solver routes and PyVRP routes solved with fixed seeds and a fixed number
of iterations, each replayed with expected durations under the simulator's rule, with a manifest of the set."""
import glob
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pyvrp import Model
from pyvrp.stop import MaxIterations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = 100
PRIZE = 1_000_000
VEHICLES = 3
SEEDS = [1, 2, 3, 4]
ITERATIONS = 100_000


class Instance:
    def __init__(self, path):
        rows = []
        text = open(path).read().splitlines()
        if any("CUST" in ln.upper() for ln in text):
            after = False
            for line in text:
                p = line.split()
                if not after:
                    after = bool(p) and p[0].upper().startswith("CUST")
                    continue
                if len(p) >= 7 and p[0].lstrip("-").isdigit():
                    rows.append(tuple(float(t) for t in p[:7]))
        else:
            for line in text:
                p = line.split()
                if len(p) < 9 or not p[0].lstrip("-").isdigit() or int(p[0]) < 0:
                    continue
                rows.append((float(p[0]), float(p[1]), float(p[2]), float(p[4]), float(p[-2]), float(p[-1]), float(p[3])))
        rows.sort(key=lambda r: r[0])
        x = np.array([r[1] for r in rows])
        y = np.array([r[2] for r in rows])
        self.prize = np.array([r[3] for r in rows])
        self.prize[0] = 0.0
        self.open = np.array([r[4] for r in rows])
        self.close = np.array([r[5] for r in rows])
        self.service = np.array([r[6] for r in rows])
        self.tmax = self.close[0]
        self.n = len(rows)
        self.dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])


def model(inst):
    t = lambda v: int(round(v * SCALE))
    m = Model()
    locs = [m.add_location(x=float(c), y=0.0) for c in range(inst.n)]
    depot = m.add_depot(locs[0], tw_early=0, tw_late=t(inst.tmax))
    for c in range(1, inst.n):
        m.add_client(locs[c], service_duration=t(inst.service[c]), tw_early=t(inst.open[c]), tw_late=t(inst.close[c]),
                     prize=int(round(inst.prize[c] * PRIZE)), required=False)
    m.add_vehicle_type(num_available=VEHICLES, start_depot=depot, end_depot=depot, tw_early=0, tw_late=t(inst.tmax),
                       shift_duration=t(inst.tmax), unit_distance_cost=1)
    for a in range(inst.n):
        for b in range(inst.n):
            if a != b:
                w = t(inst.dist[a, b])
                m.add_edge(locs[a], locs[b], distance=w, duration=w)
    return m


def replay(inst, routes):
    served = skipped = 0
    prize = 0.0
    ends = []
    for lane in routes:
        cur, now = 0, 0.0
        for c0 in lane:
            c = c0 + 1
            arrival = now + inst.dist[cur, c]
            start = max(arrival, inst.open[c])
            if arrival > inst.close[c] or start + inst.service[c] + inst.dist[c, 0] > inst.tmax:
                skipped += 1
                continue
            now = start + inst.service[c]
            cur = c
            served += 1
            prize += inst.prize[c]
        ends.append(round(now + inst.dist[cur, 0], 2))
    return served, skipped, prize, ends


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def entry(path, source, seed, iterations, inst, routes):
    served, skipped, prize, ends = replay(inst, routes)
    return {"path": os.path.relpath(path, ROOT), "source": source, "seed": seed, "iterations": iterations, "served": served,
            "skipped": skipped, "prize_det": prize, "ends": ends, "sha256_16": sha(path)}


def instance(name):
    return Instance(os.path.join(ROOT, "instances", "cordeau" if name.startswith("pr") else "solomon", f"{name}.txt"))


def solve(name, seed):
    best = model(instance(name)).solve(stop=MaxIterations(ITERATIONS), seed=seed, display=False).best
    return [[int(a.idx) for a in r.schedule() if str(a.type).endswith("CLIENT")] for r in best.routes()], bool(best.is_feasible())


def main():
    name = sys.argv[1]
    inst = instance(name)
    out = os.path.join(ROOT, "results", "refset", name)
    os.makedirs(out, exist_ok=True)
    ref = os.path.join(ROOT, "results", "reference")
    entries = []
    for src in sorted(glob.glob(os.path.join(ref, "routes", f"{name}_cuopt_route*.json"))) + \
            sorted(glob.glob(os.path.join(ref, "routes_pyvrp", f"{name}_pyvrp_route.json"))):
        dst = os.path.join(out, os.path.basename(src))
        shutil.copyfile(src, dst)
        d = json.load(open(dst))
        entries.append(entry(dst, "stage1_" + d["solver"], None, None, inst, d["routes"]))
    with ProcessPoolExecutor(len(SEEDS)) as ex:
        solved = list(ex.map(solve, [name] * len(SEEDS), SEEDS))
    for seed, (routes, feasible) in zip(SEEDS, solved):
        served, _, prize, _ = replay(inst, routes)
        dst = os.path.join(out, f"{name}_pyvrp_seed{seed}_it{ITERATIONS}.json")
        json.dump({"inst": name, "solver": "pyvrp", "seed": seed, "iterations": ITERATIONS, "m": VEHICLES,
                   "feasible": feasible, "routes": routes, "n_served": served, "prize_det": prize}, open(dst, "w"))
        entries.append(entry(dst, "pyvrp", seed, ITERATIONS, inst, routes))
    man = {"inst": name, "m": VEHICLES, "scale": SCALE, "prize_scale": PRIZE, "seeds": SEEDS, "iterations": ITERATIONS,
           "routes": entries, "sha256_16": hashlib.sha256("".join(e["sha256_16"] for e in entries).encode()).hexdigest()[:16]}
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"{name}: {len(entries)} routes, " + " ".join(f"{e['source']}:{e['served']}/{e['skipped']}" for e in entries)
          + f", set {man['sha256_16']}")


if __name__ == "__main__":
    main()
