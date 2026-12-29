# Night, darkness and road features in 1.3 million crashes

Road agencies use crash data to decide where to add lights, which roads to redesign, and how to respond to a crash.
This study rebuilds three common statistics on ten years of crashes in Southeast Michigan and finds that each one,
read the usual way, points the decision in the wrong direction.

[Project page](https://audreylyu.github.io/michigan-crash-severity/) · [Paper (PDF)](docs/paper.pdf) · [Video](https://youtu.be/x9Yvdt7KBwQ)

## Findings

| Decision | The usual statistic says | The matching comparison says |
|---|---|---|
| Where to add lights | A regional model: unlit darkness is safer than daylight (odds ratio 0.91) | At the same hour, pedestrian crashes in darkness have 1.71 times the odds of a severe outcome; other crashes show no increase. Deer collisions had hidden this. |
| Which roads to redesign | A screen ranks roads by spare capacity | The first tenth of its miles covers 6.7% of the severe crashes of the next five years. Crash history covers 31.9% on the same number of miles. |
| How to respond | A model that reads the full police report predicts severity well | Only 8% of its skill exists before the crash, and 76% with the first notification. |

Severe means that someone was killed or seriously injured. All results are associations.

## Run it

```bash
conda env create -f environment.yml && conda activate crash-severity
pytest               # checks of the core functions, no data needed
make download        # four public SEMCOG layers, about 650 MB
make -j3 tables      # every result table; the bootstraps and the neural networks take a few hours
make paper           # numbers, figures, PDF and project page
```

The result tables are in the repository, so `outputs/tables` can be read without running anything. The raw layers are
not included; the study used the versions of 29 November 2026, and `python analysis/download.py --counts` shows whether
the public layers have changed since.

## Layout

| Path | Contents |
|---|---|
| `analysis/download.py`, `link_roads.py`, `link_capacity.py`, `build_tables.py` | data, and the links between crashes, roads, pavement and the capacity screen |
| `analysis/severity.py`, `darkness_robustness.py`, `khb_sensitivity.py`, `population_scan.py` | night gap, same-hour darkness, deer, decomposition |
| `analysis/roadway.py`, `road_rates.py`, `screen_*.py`, `feasibility_frontier.py` | road features at equal traffic, and the screen as a priority list |
| `analysis/count_models.py`, `tier_*.py` | crash counts in later years, and what is known at each stage |
| `analysis/build_graph.py`, `learning_data.py`, `rank_*.py`, `fix_robustness.py` | learned rankings: boosted trees, multilayer perceptron, graph network |
| `analysis/make_*.py`, `paper/` | every number, figure and table of the paper; the script stops if the text no longer matches the results |
| `scripts/` | the project page |

## Credits

By Audrey Lyu. This independent study grew out of a four-person team project in DSA 6000, Data Science and Analytics, at
Wayne State University. For this version I wrote a new download, road linkage and count model and recomputed every
result; no code of the team repository is used. I thank Ted Tansley, whose pipeline I used to check my linkage (both
agree on all 1,298,434 crashes that they share), Ashana Durham and Louis Scarozza.

**Data.** Southeast Michigan Council of Governments (SEMCOG), used under its
[license agreement](https://maps-semcog.opendata.arcgis.com/pages/copyright-license-agreement).
Copyright © 2026 SEMCOG. All Rights Reserved. Reproduction or Use Without Permission is Prohibited.
The MIT license of this repository covers the code, not the data or the figures and tables derived from it.
