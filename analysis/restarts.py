"""SI-GP against NS-GP restarted on the further seeds: each side keeps the run of best training prize, with the same number
of restarts on both sides and with as many restarts of NS-GP as take the time of the SI-GP ones, rounded up."""
import csv
import json
import math
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")


def pools(inst):
    train = {}
    for r in csv.DictReader(open(os.path.join(RUNS, inst, "train.csv"))):
        train.setdefault(r["run"], {})[int(r["seed"])] = float(r["train"])
    extra = sorted(run for run in train if run.startswith("nsgp_extra_"))
    out = []
    for runs in ([f"nsgp_{k}" for k in (1, 2, 3, 4)] + extra, [f"sigp_{k}" for k in (1, 2, 3, 4)]):
        pairs = []
        for run in runs:
            finals = json.load(open(os.path.join(RUNS, inst, run + ".json")))["finals"]
            pairs += [(train[run][x["seed"]], x["test"]) for x in finals]
        out.append(pairs)
    return out


def best_of(runs, n):
    groups = {}
    for tr, te in runs:
        groups.setdefault(tr, []).append(te)
    acc, below = 0.0, 0
    for tr in sorted(groups):
        upto = below + len(groups[tr])
        acc += ((upto / len(runs)) ** n - (below / len(runs)) ** n) * st.mean(groups[tr])
        below = upto
    return acc


def main():
    seconds = {}
    for line in open(os.path.join(ROOT, "results", "times.txt")):
        inst, arm, s = line.split()
        seconds[(inst, arm)] = float(s)
    same, timed = {n: [] for n in (1, 2, 4)}, {n: [] for n in (1, 2, 4)}
    for inst in sorted(os.listdir(RUNS)):
        a, g = pools(inst)
        base = st.mean(te for _, te in a)
        c = seconds[(inst, "sigp")] / seconds[(inst, "nsgp")]
        for n in (1, 2, 4):
            vg = 100 * (best_of(g, n) - base) / base
            same[n].append(vg - 100 * (best_of(a, n) - base) / base)
            timed[n].append(vg - 100 * (best_of(a, math.ceil(n * c)) - base) / base)
    for n in (1, 2, 4):
        print(f"{n} restarts: same number {st.mean(same[n]):+.2f} pp, above on {sum(v > 0 for v in same[n])}/40; "
              f"same time {st.mean(timed[n]):+.2f} pp, above on {sum(v > 0 for v in timed[n])}/40")


if __name__ == "__main__":
    main()
