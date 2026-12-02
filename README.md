# Battery TSFM: frozen Chronos-T5-Tiny for joint SOH and RUL prediction (HUST)

Code, data split, random seeds, trained weights and test-set predictions for the paper

> **An explainable parameter-efficient multi-task framework for simultaneous state-of-health and remaining-useful-life prediction of lithium-ion batteries using a frozen time-series foundation model**
> Lomada Sahithi, K. Anitha

The model combines a frozen Chronos-T5-Tiny encoder (used on the capacity curve of each discharge) with a raw-signal branch, a lightweight fusion adapter and SOH/RUL heads. It has **124,802 trainable parameters**, and the frozen encoder adds 4,196,736 parameters at inference. The XAI method is signed region–feature occlusion with training-donor replacement.

## Data

HUST battery dataset (77 LFP cells): <https://data.mendeley.com/datasets/nsc7hnsg4s/2>.
The dataset is not redistributed here. Download it and point `HUST_DATA` to the folder that contains the `*.pkl` files (`nsc7hnsg4s-2/our_data/our_data`).

- **SOH** = min(Q(t) / Q(first cycle) × 100, 100).
- **RUL** = the dataset's `rul` field. This is the number of cycles to the **last recorded cycle** of the cell (RUL = 1 there), not to an 80% threshold. The last recorded SOH is 71.4–76.0%.
- **Input**: discharge segment of each cycle (current, voltage, capacity, time), linearly resampled to 256 points and z-scored with training-set statistics.

## Split and seeds

- `splits/battery_split.csv`: battery-level split, with 53 training, 11 validation and 13 test cells (97,983 / 22,991 / 25,148 cycles). No cell appears in more than one set.
- Seeds for the three-seed Chronos ablation (Table 3): **0, 1, 2** (notebook cell "REVISION C10"). The other models and ablations are single runs.
- Battery-level bootstrap: 2,000 resamples of the 13 test cells, NumPy `default_rng(0)`.

## Contents

| Path | What it is |
|---|---|
| `notebooks/battery_tsfm_hust_kaggle.ipynb` | Full Kaggle notebook as run (Tesla T4). Cells are kept in their original, partly non-linear order; see the cell map below. |
| `weights/best_v3_final.pt` | Proposed model (originally reported run; SOH R² 0.911, RUL R² 0.881). |
| `weights/best_lstm_model.pt`, `best_cnn_model.pt` | LSTM and 1D-CNN baselines. |
| `weights/ablation_*.pt` | Ablations: no Chronos, no raw features, SOH-only and RUL-only. |
| `results/predictions/*.npz` | Test-set predictions (`soh_pred`, `soh_true`, `rul_pred`, `rul_true`) for every model and ablation, in the order of `results/test_meta.npz`. XGBoost weights were not saved; its predictions are included. |
| `results/seed_ablation/` | `C10_runs.csv` (all 9 runs) and per-run predictions. The predictions file for `full_pretrained` seed 0 was not saved, but its metrics are in the CSV. |
| `results/test_meta.npz` | Cell id, cycle number, true SOH and RUL for each of the 25,148 test cycles. |
| `results/labels_train_test.npz` | Training and test labels (used by the reference predictors). |
| `results/xai/xai_local.npz` | Signed attributions (N × task × region × feature) for the main 200-cycle sample and the stratified 208-cycle sample. |
| `analysis/` | Scripts for the revision analyses (below). |

## Reproducing the revision analyses (CPU, no GPU needed)

```bash
pip install -r requirements.txt
python analysis/revision_analysis.py   # Table 2 CIs + reference predictors, Table 3, Appendix A (Tables A1-A3)
python analysis/xai_summary.py         # Tables 5-6 shares, Fig. 4 example cycles
```

Both scripts only use the saved predictions and attributions. Their output matches the values in the paper.

To recompute from raw data (requires the HUST download and the `amazon/chronos-t5-tiny` checkpoint from Hugging Face):

```bash
export HUST_DATA=/path/to/nsc7hnsg4s-2/our_data/our_data
python analysis/make_labels.py "$HUST_DATA"   # results/labels_train_test.npz
python analysis/run_xai_samples.py            # results/xai/xai_local.npz (about 5 min on CPU)
```

`analysis/common.py` rebuilds the model and the default Chronos tokenizer (MeanScaleUniformBins: mean-absolute scaling, 4,093 bins in [−15, 15], EOS appended and its embedding dropped). With `weights/best_v3_final.pt` it reproduces the saved predictions to within 1e-5 % SOH and 0.01 cycles RUL.

## Notebook cell map (1-based cell numbers, as referred to in the notebook comments)

| Cells | Purpose |
|---|---|
| 98–108 | Data preparation: 256-point resampling, battery-level split (Step 20), normalization (Steps 21–24) |
| 20 | Kaggle session setup (load Chronos-T5-Tiny, paths) |
| 26 | Precompute frozen Chronos embeddings of the capacity curve |
| 27 | Train the proposed model (v3) |
| 29–31 | Original XAI and figures |
| 32–34 | LSTM, 1D-CNN and XGBoost baselines |
| 35–37 | Ablations: no Chronos, no raw features, single-task |
| 38 | XAI on baselines |
| 164–168 | Revision C3: without the capacity channel and partial discharge windows (Table 4) |
| 169–170 | Revision C6: zero vs in-distribution occlusion, integrated gradients, GradientSHAP, deletion/insertion tests (Tables 7–8, Figs. 2–3) |
| 171 | Revision C9: cross-model XAI with training-donor occlusion (Table 9, Fig. 5) |
| 172 | Revision C10: three-seed Chronos ablation, including randomly initialised Chronos (Table 3, Fig. 1) |

Cells 55–97 and 111–162 are earlier development steps (Colab), kept for completeness.

## Environment

Training: Kaggle, NVIDIA Tesla T4, PyTorch, `chronos-forecasting`, XGBoost. The analysis scripts were checked with Python 3.13, PyTorch 2.11 (CPU), NumPy 2.3, pandas 3.0 and transformers 5.6.
