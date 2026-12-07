# Datasets

Five public benchmarks were used. None is redistributed in this package; all are
downloadable from the sources below and none was modified beyond the standard
train/validation/test split that ships with the benchmark.

| Dataset | File expected at `data/` | Channels | Length used | Source |
|---|---|---:|---|---|
| ETTh1 | `ETTh1.csv` | 7 | 17,420 hourly steps | ETT benchmark, distributed with the Informer / Autoformer codebases |
| ETTh2 | `ETTh2.csv` | 7 | 17,420 hourly steps | same |
| ETTm1 | `ETTm1.csv` | 7 | 69,680 15-minute steps | same |
| Weather | `weather.csv` | 21 | 52,696 10-minute steps | Jena climate record, as used in the same line of work |
| Electricity | `electricity.csv` | 321 | 26,304 hourly steps | UCI Electricity Load Diagrams, as used in the same line of work |

Splits follow the upstream scripts exactly (ETT: 12/4/4 months; Weather: 70/10/20%;
Electricity: 70/10/20%). Windows are left-aligned and non-overlapping across the test
split; `seq_len = 512`, `pred_len = 96`.

## Where to get them

- ETT (ETTh1, ETTh2, ETTm1), Weather and Electricity are the standard files used by
  Informer, Autoformer, DLinear and PatchTST. The four ETT/Weather files are available from
  the Autoformer repository (`https://github.com/thuml/Autoformer`, `dataset/` directory);
  Electricity is available from the same directory and, in its original form, from
  `https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014`.
- The audit only needs the CSVs placed at `data/<name>.csv` with a `date` column followed by
  the channel columns. No preprocessing step beyond the loader in `code/experiments/`.

## Scope note

Electricity (321 channels) is a **boundary check, not a result**: it was run with a single
seed, and it is the one dataset on which the "1-NN dominated" description degrades (the row
maximum is no longer dominated by a single near neighbour at that width). It carries no
directional conclusion in the paper, and it is not used to support any claim about the
sampler. It is listed here because a reader reproducing the figures will otherwise wonder why
321 channels appear in one panel and nowhere else.
