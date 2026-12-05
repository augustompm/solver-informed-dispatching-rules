"""Chooses the terminal subset of one instance: the champion with the best thirty-seed training mean among the searches on
its four candidate lists, ties to the earlier list, and prints its terminals for the final evolution."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LISTS = ("route_L", "route_Lbar", "set_L", "set_Lbar")
CHAMPION = re.compile(r"^CHAMPION train-30 ([0-9.]+) \| evals \d+ \| terms: (.*)$", re.M)

inst = sys.argv[1]
found = {}
for name in LISTS:
    m = CHAMPION.search(open(os.path.join(ROOT, "results", "ga", f"{inst}_{name}.log")).read())
    if m is None:
        sys.exit(f"no champion in the search on {name}")
    found[name] = (float(m.group(1)), m.group(1), m.group(2).strip())
best = LISTS[0]
for name in LISTS[1:]:
    if found[name][0] > found[best][0]:
        best = name
terms = found[best][2]
line = f"{inst} {best} train30 " + " ".join(f"{n} {found[n][1]}" for n in LISTS) + f" terms {terms}"
open(os.path.join(ROOT, "results", "ga", f"{inst}_choice.txt"), "w").write(line + "\n")
print("none" if terms == "(base)" else terms)
