"""The main results table of the article as LaTeX: gains of the manual and SI-GP terminal sets over NS-GP per instance,
on the published seeds and on the further seeds, bold where the Holm-adjusted Wilcoxon test is significant."""
import json
import os
import statistics as st

from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "runs")
FAMILIES = [("c1", "c10"), ("c2", "c20"), ("r1", "r10"), ("r2", "r20"), ("rc1", "rc10"), ("rc2", "rc20"),
            ("pr01-05", "pr0"), ("pr11-15", "pr1")]


def family(inst):
    return next(name for name, prefix in FAMILIES if inst.startswith(prefix))


def scores(inst, arm, lots):
    alias = os.path.join(ROOT, inst, f"{arm}.txt")
    if os.path.exists(alias):
        arm = open(alias).read().strip()
    out = []
    for k in lots:
        path = os.path.join(ROOT, inst, f"{arm}_{k}.json")
        out += [x["test"] for x in sorted(json.load(open(path))["finals"], key=lambda x: x["seed"])]
    return out


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def compare(x, y, base):
    d = [p - q for p, q in zip(x, y)]
    return 100 * st.mean(d) / st.mean(base), wilcoxon(d).pvalue if any(d) else 1.0


def cell(pct, p, versus=None):
    s = "%+.2f" % pct
    if p < 0.05:
        s = "\\textbf{%s}" % s
    if versus is not None and versus[1] < 0.05:
        s += "$^{%s}$" % ("\\uparrow" if versus[0] > 0 else "\\downarrow")
    return s


def main():
    insts = sorted(os.listdir(ROOT), key=lambda i: ([f for f, _ in FAMILIES].index(family(i)), i))
    cols = {}
    for lots in ([0], [1, 2, 3, 4]):
        rows = []
        for i in insts:
            a, e, g = (scores(i, arm, lots) for arm in ("nsgp", "manual", "sigp"))
            rows.append((st.mean(a), compare(e, a, a), compare(g, a, a), compare(g, e, a)))
        h = [holm([r[j][1] for r in rows]) for j in (1, 2, 3)]
        cols[lots[0]] = [(r[0], (r[1][0], h[0][k]), (r[2][0], h[1][k]), (r[3][0], h[2][k])) for k, r in enumerate(rows)]
    lines = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
             " & & \\multicolumn{3}{c}{Published protocol (seeds 0--29)} & \\multicolumn{3}{c}{Further runs (seeds 30--149)} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "Dataset & Instance & NS-GP & Manual (\\%) & SI-GP (\\%) & NS-GP & Manual (\\%) & SI-GP (\\%) \\\\", "\\midrule"]
    prev = None
    for k, i in enumerate(insts):
        f = family(i)
        if prev is not None and f != prev:
            lines.append("\\addlinespace")
        row = [f if f != prev else "", i]
        for lot in (0, 1):
            m, e, g, ge = cols[lot][k]
            row += ["%.2f" % m, cell(*e), cell(*g, ge)]
        lines.append(" & ".join(row) + " \\\\")
        prev = f
    mean = lambda lot, j: st.mean(r[j][0] for r in cols[lot])
    lines += ["\\midrule", "\\multicolumn{2}{l}{Mean of the 40} & & %+.2f & %+.2f & & %+.2f & %+.2f \\\\" % (
        mean(0, 1), mean(0, 2), mean(1, 1), mean(1, 2)), "\\bottomrule", "\\end{tabular}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
