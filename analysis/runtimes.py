"""Seconds of one complete GP run of thirty seeds with the NS-GP and with the SI-GP terminal set, as rows of the runtime
table for the instances given, and the ratio between the two over every instance timed."""
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def customers(inst):
    if inst.startswith("pr"):
        return int(open(os.path.join(ROOT, "instances", "cordeau", inst + ".txt")).readline().split()[2])
    rows = [ln.split() for ln in open(os.path.join(ROOT, "instances", "solomon", inst + ".txt"))]
    return sum(1 for r in rows if len(r) == 7 and r[0].isdigit()) - 1


def main():
    seconds = {}
    for line in open(os.path.join(ROOT, "results", "times.txt")):
        inst, arm, s = line.split()
        seconds[(inst, arm)] = float(s)
    for inst in sys.argv[1:]:
        a, g = seconds[(inst, "nsgp")], seconds[(inst, "sigp")]
        terms = len(json.load(open(os.path.join(ROOT, "results", "runs", inst, "sigp_0.json")))["vocab_extra"])
        print("%s & %d & %d & %.1f & %.1f & %.2f \\\\" % (inst, customers(inst), terms, a, g, g / a))
    ratio = {i: seconds[(i, "sigp")] / seconds[(i, "nsgp")] for i, arm in seconds if arm == "nsgp"}
    top = max(ratio, key=ratio.get)
    print(f"ratio over {len(ratio)} instances: median {st.median(ratio.values()):.2f}, largest {ratio[top]:.2f} on {top}")


if __name__ == "__main__":
    main()
