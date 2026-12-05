"""The control table of the article as LaTeX: each control against NS-GP and SI-GP on the further seeds it shares with
them, with the instances where SI-GP is significantly above or below the control after Holm adjustment."""
import json
import os
import statistics as st

from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ARMS = [("random_list", "Same GA on a list drawn at random"),
        ("mei", "Selection of Mei et al. (2017), as published"),
        ("mei_walk", "Selection of Mei et al. (2017), vote by walk policy"),
        ("vanilla_ga", "Vanilla binary GA on the same list"),
        ("all_listed", "All listed terminals, no selection"),
        ("one_subset", "One subset for every instance"),
        ("nsgp_population", "NS-GP, larger population (same time, final engine)"),
        ("nsgp_generations", "NS-GP, more generations (same time, final engine)"),
        ("nsgp_population_earlier", "NS-GP, larger population (same time, earlier engine)"),
        ("nsgp_generations_earlier", "NS-GP, more generations (same time, earlier engine)")]


def tests(path):
    return [x["test"] for x in sorted(json.load(open(path))["finals"], key=lambda x: x["seed"])]


def files(arm, inst):
    alias = os.path.join(ROOT, "controls", arm, inst + ".txt")
    if os.path.exists(alias):
        arm = open(alias).read().strip()
    if arm == "nsgp":
        return {b: os.path.join(ROOT, "runs", inst, f"nsgp_{b}.json") for b in (1, 2, 3, 4)}
    paths = {b: os.path.join(ROOT, "controls", arm, f"{inst}_{b}.json") for b in (1, 2, 3, 4)}
    return {b: p for b, p in paths.items() if os.path.exists(p)}


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def compare(x, y, base):
    d = [p - q for p, q in zip(x, y)]
    return 100 * st.mean(d) / st.mean(base), wilcoxon(d).pvalue if any(d) else 1.0


def main():
    lines = ["\\begin{tabular}{@{}p{4.3cm}rrrrrr@{}}", "\\toprule",
             " & & \\multicolumn{2}{c}{Gain over NS-GP (\\%)} & & \\multicolumn{2}{c}{SI-GP vs.\\ control} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}",
             "Control & Instances & Control & SI-GP & Difference & above & below \\\\", "\\midrule"]
    for arm, label in ARMS:
        insts = sorted({f.split("_")[0].split(".")[0] for f in os.listdir(os.path.join(ROOT, "controls", arm))})
        rows = []
        for inst in insts:
            x, g, a = [], [], []
            for b, p in sorted(files(arm, inst).items()):
                x += tests(p)
                g += tests(os.path.join(ROOT, "runs", inst, f"sigp_{b}.json"))
                a += tests(os.path.join(ROOT, "runs", inst, f"nsgp_{b}.json"))
            rows.append((compare(x, a, a)[0], compare(g, a, a)[0], compare(g, x, a)))
        h = holm([r[2][1] for r in rows])
        mean = lambda j: st.mean(r[j] if j < 2 else r[2][0] for r in rows)
        above = sum(1 for r, p in zip(rows, h) if p < 0.05 and r[2][0] > 0)
        below = sum(1 for r, p in zip(rows, h) if p < 0.05 and r[2][0] < 0)
        lines.append("\\raggedright %s & %d & %+.2f & %+.2f & %+.2f & %d & %d \\\\" % (
            label, len(rows), mean(0), mean(1), mean(2), above, below))
    lines += ["\\bottomrule", "\\end{tabular}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
