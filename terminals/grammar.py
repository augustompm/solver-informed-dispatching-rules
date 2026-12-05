"""The candidate terminals of the grammar, in their fixed order, and the baseline terminals as decision table columns.
A cell reads a policy rolled out from the candidate over a horizon, plain or stressed, through one projection."""
POLICIES = ("tx", "scorehi", "scorelo", "durhi", "durlo", "tohi", "tolo", "tchi", "tclo", "tahi", "talo", "trhi", "trlo",
            "tsvhi", "tsvlo", "tfvhi", "tfvlo", "slhi", "sllo")
HORIZONS = (1, 2, 3, 5)
OUTCOMES = ("prz", "cnt", "tim", "slk", "feas")
RISKS = ("maw", "paw", "dsp")
BASE = ("SCORE", "DUR", "TO", "TC", "TA", "TR", "TSV", "TFV", "SL", "RemT", "NS")
STATE = ("s.sat", "s.vfr", "s.nfe")


def cells():
    out = [f"R{p}.K{k}.{s}{o}" for p in POLICIES for s in ("", "s.") for k in HORIZONS for o in OUTCOMES]
    out += ["R.K0.feas", "R.K0.s.feas"]
    return out + [f"R{p}.K{k}.{r}" for p in POLICIES for k in HORIZONS for r in RISKS]
