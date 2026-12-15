# Machine Learning-Based Energy Optimization in IoT Sensor Networks

Reproducible code for the paper *"Machine Learning-Based Energy Optimization in IoT Sensor Networks Using
Closed-Loop Trained Dual Prediction"* (IEEE conference
format, `paper/`).

A sensor node and the sink run the **same** predictor. The node transmits a reading only when
the shared prediction misses it by more than a user-set error bound ε; otherwise both sides
keep the prediction. The sink's reconstruction is therefore never further than ε from the true
reading. We train small ML predictors (ridge regression and a one-hidden-layer MLP)
**in closed loop**, on the reconstructed histories they will actually see when deployed. We
evaluate them on the real Intel Berkeley Research Lab (IBRL) trace with a CC2420/MSP430 energy
model and multi-hop routing over the measured link qualities.

## 1. Dataset (real, public, widely used)

Intel Berkeley Research Lab data, 54 Mica2Dot motes, 28 Feb – 5 Apr 2004
(P. Bodik, W. Hong, C. Guestrin, S. Madden, M. Paskin, R. Thibaux).
Official page: http://db.csail.mit.edu/labdata/labdata.html

| file | content | used for |
|---|---|---|
| `data/raw/data.txt` | 2,313,682 readings: date, time, epoch, moteid, temperature, humidity, light, voltage | all experiments |
| `data/raw/connectivity.txt` | per-link packet delivery probability between motes | multi-hop routing / ETX |
| `data/raw/mote_locs.txt` | x, y coordinates (m) of the 54 motes | topology figure |

`get_data.sh` downloads the official files. In the environment where these results were produced,
the official host was not reachable. The byte-identical original `data.txt`
(150,910,946 bytes, 2,313,682 lines) was therefore taken from a public GitHub mirror
(`linsea423/Intel_Lab_Data`, `data.zip`). `connectivity.txt` came from
`cdslabamotong/CommunicationModelLearning`, and the mote coordinates from
`igorfarias30/IoTDataIntel`. Run `python src/check_data.py` to verify the line count and checksum.

## 2. Run everything

```bash
pip install -r requirements.txt
gunzip -k data/raw/data.txt.gz   # the original trace is included (or: bash get_data.sh)
cd src
python prepare_data.py           # cleaning, 1-min resampling, train/val/test split
python train_eval.py --var temp  # ~25 min on 2 CPU cores
python train_eval.py --var hum   # ~20 min (can run in parallel with the line above)
python merge_results.py          # merges the two runs into results/*.csv
python make_figures.py           # energy model, statistics, figures, LaTeX tables
```

All random seeds are fixed (0, 1, 2), so a rerun reproduces the numbers in the paper.
`python train_eval.py --quick` runs a 3-minute smoke test (temperature, ε = 0.2 °C, one seed).

## 3. Layout

```
src/prepare_data.py   cleaning (range + Hampel filter), 1-min grid, split
src/dps.py            numba dual-prediction simulators (learned model, NLMS, DBP)
src/common.py         loading, splits, open-loop training windows
src/train_eval.py     training (open- and closed-loop), validation tuning, test simulation
src/energy.py         CC2420 / MSP430 energy model, ETX routing over the IBRL links
src/make_figures.py   statistics (Wilcoxon), figures, LaTeX tables
results/              CSV outputs (per mote, summaries, energy, tuning, logs)
figures/              PDF figures used in the paper
paper/                IEEE conference paper (LaTeX source + compiled PDF)
```

## 4. Overleaf

Upload `paper_overleaf.zip` with Overleaf → New Project → Upload Project. It contains `main.tex`,
`references.bib` and the figures. It compiles with the default pdfLaTeX + BibTeX settings.
