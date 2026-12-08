# SI-GP: solver-informed evolution of dispatching rules

Code, benchmark instances and campaign results of the article *Solver-Informed Evolution of Interpretable Dispatching
Rules for the Stochastic Team Orienteering Problem with Time Windows*.

The tag `v1-preprint` holds the code of the preprint (Research Square, doi:10.21203/rs.3.rs-10744997/v1). This branch holds the final version used in the article.

## Layout

| Folder | Content |
| --- | --- |
| `engine/` | instance reader, simulator, GP and the CUDA engine |
| `terminals/` | grammar of candidate terminals (`cell` in the code and in the files), decision tables, screening and ranking |
| `reference/` | reference set of routes computed with PyVRP |
| `select/` | subset search and choice of the list |
| `evolve/` | final GP runs |
| `verify/` | exactness checks against `verify/golden/` |
| `analysis/` | tables of the article computed from `results/` |
| `instances/` | Solomon and Cordeau benchmark instances |
| `results/` | campaign data, described below |

## Requirements

- g++ with C++20 (tested with 13.3 and 15.2)
- CUDA 13.3 and an NVIDIA GPU (tested on an RTX 5090, driver 595.91.07)
- Python 3.12 with the packages of `requirements.txt`

## Build and check

```
make
make check
bin/verify_warp 64 results/runs/c101/sigp_0.json
```

`make check` compares the instance reader, random numbers, rule compiler, simulator and GP with `verify/golden/` on the
processor. `verify_warp` simulates the final rules of a run file on the processor and on the GPU and compares every value.

## Run one instance

```
bash run.sh c101
```

All programs run from the repository root. `run.sh` screens the grammar, builds the reference set, ranks the candidate terminals,
runs the subset search on the four lists, chooses one and runs the final GP with the NS-GP and with the chosen
terminal set. It needs the solver routes in `results/reference/` and the thirty baseline rules in `results/baseline/`.

The terminals with a risk projection call `erfc` of the C library, whose last bit can differ between systems. Such a difference can turn a
tie of the ranking into an order without changing the lists: on pr15, 24 of the 6123 pairs of one of them move between
Ubuntu 24.04 and Ubuntu 26.04. The files in `results/` are the campaign records.

## Tables of the article

```
python3 analysis/table.py
python3 analysis/controls.py
python3 analysis/restarts.py
python3 analysis/runtimes.py c101 r201 pr14 pr15
```

## Results

| Path | Content |
| --- | --- |
| `results/baseline/` | the thirty NS-GP rules per instance and their mean test prize |
| `results/reference/` | routes of the offline solvers, computed once |
| `results/screen/`, `refset/`, `rank/`, `lists/` | outputs of the screening, reference set, ranking and lists |
| `results/ga/` | logs of the subset search on the four lists and the list chosen |
| `results/runs/<instance>/` | final GP runs, described below |
| `results/controls/<control>/` | runs of the controls of the article |
| `results/times.txt` | seconds of one complete GPHH execution of thirty seeds on the RTX 5090 |

In `results/runs/<instance>/`, `nsgp_<k>.json`, `manual_<k>.json` and `sigp_<k>.json` hold thirty GP runs with the
NS-GP terminal set, the manual terminal set of the preprint and the terminal set chosen by SI-GP. Lot 0 uses seeds 0 to 29
and lots 1 to 4 use seeds 30 to 149. `nsgp_extra_<j>.json` are further NS-GP runs used for restarts, and `train.csv`
gives the training prize of every final rule. Where the preprint kept the NS-GP terminal set, `manual.txt` names
`nsgp`. In `results/controls/`, a file `<instance>.txt` names the run set a control coincides with on that instance,
and `factors.txt` gives the time factor of this version and of an earlier one.

## License

MIT, see `LICENSE`.
