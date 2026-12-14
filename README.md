# Battery TSFM: frozen Chronos-T5-Tiny for joint SOH and RUL prediction (HUST)

Code, data split, random seeds, trained weights and test-set predictions for the paper

> **An explainable parameter-efficient multi-task framework for simultaneous state-of-health and remaining-useful-life prediction of lithium-ion batteries using a frozen time-series foundation model**
> Lomada Sahithi, K. Anitha

The model combines a frozen Chronos-T5-Tiny encoder (used on the capacity curve of each discharge) with a raw-signal branch, a lightweight fusion adapter and SOH/RUL heads. It has **124,802 trainable parameters**, and the frozen encoder adds 4,196,736 parameters at inference. The XAI method is signed region–feature occlusion with training-donor replacement.

## Data

HUST battery dataset (77 LiFePO₄/graphite cells, 1.1 Ah nominal capacity): <https://data.mendeley.com/datasets/nsc7hnsg4s/2> (DOI 10.17632/nsc7hnsg4s.2; Ma et al., Energy Environ. Sci. 15 (2022) 4083–4094).
The dataset is not redistributed here. Download it and point `HUST_DATA` to the folder that contains the `*.pkl` files (`nsc7hnsg4s-2/our_data/our_data`).

- **SOH** = min(Q(t) / Q(first cycle) × 100, 100).
- **RUL** = the dataset's `rul` field: the number of cycles to the **last recorded cycle** of the cell (RUL = 1 there). Every test ended when the discharge capacity reached 880 mAh (880.0–880.8 mAh in all 77 cells), i.e. **80% of the nominal 1.1 Ah**, so this is RUL to 80% of nominal capacity. Relative to the first measured capacity the last cycle is at 71.4–76.0% SOH; in the test cells SOH first falls below 80% of the first-cycle capacity 148–406 cycles (median 187) before the last cycle.
- **Discharge protocols**: each cell has its own protocol (three constant-current stages at 1C–5C switching after about 420, 640 and 860 mAh of discharged capacity, then 2C to the cut-off). No two cells share a protocol, so the battery-level split also holds out the test protocols (paper Table A.6; `analysis/protocol_checks/protocols.json`).
- **Input**: discharge segment of each cycle (current, voltage, capacity, time), linearly resampled to 256 points and z-scored with training-set statistics.

## Split and seeds

- `splits/battery_split.csv`: battery-level split, with 53 training, 11 validation and 13 test cells (97,983 / 22,991 / 25,148 cycles). No cell appears in more than one set.
- Seeds **0, 1, 2** are used for the proposed model and its Chronos ablation (Table 3; notebook cell "REVISION C10") and for the LSTM and 1D-CNN baselines (Table 2; `analysis/baseline_seeds/`). XGBoost (histogram method, no subsampling) and ridge regression are deterministic. The remaining ablations, Table 4 and the per-battery and life-stage analyses are single runs; the single unseeded run of the first version (`weights/best_v3_final.pt`) is used where its weights are analysed (Table 4, Tables A.1–A.4, XAI).
- Grouped 5-fold cross-validation (Table A.5): the 77 cells are permuted with NumPy `default_rng(0)` and split into five folds (fold lists in `analysis/feature_cv/results.json`).
- Battery-level bootstrap: 2,000 resamples of the 13 test cells, NumPy `default_rng(0)`.

## Contents

| Path | What it is |
|---|---|
| `notebooks/battery_tsfm_hust_kaggle.ipynb` | Full Kaggle notebook as run (Tesla T4). Cells are kept in their original, partly non-linear order; see the cell map below. |
| `notebooks/baseline_seeds_kaggle.ipynb` | Separate one-cell Kaggle notebook (Tesla T4) that trained the LSTM and 1D-CNN with seeds 0–2 for Table 2; same code as `analysis/baseline_seeds/baseline_seeds_kaggle.py`. Its run log is `results/baseline_seeds/kaggle_run.log`. |
| `weights/best_v3_final.pt` | Proposed model (originally reported run; SOH R² 0.911, RUL R² 0.881). |
| `weights/best_lstm_model.pt`, `best_cnn_model.pt` | LSTM and 1D-CNN baselines from the first single run (used for Table 9, Fig. 5 and Tables A.1–A.4). The seeded runs of Table 2 saved predictions only. |
| `weights/ablation_*.pt` | Ablations: no Chronos, no raw features, SOH-only and RUL-only. |
| `results/predictions/*.npz` | Test-set predictions (`soh_pred`, `soh_true`, `rul_pred`, `rul_true`) for every model and ablation, in the order of `results/test_meta.npz`. XGBoost weights were not saved; its predictions are included. |
| `results/seed_ablation/` | `C10_runs.csv` (all 9 runs) and per-run predictions. The predictions file for `full_pretrained` seed 0 was not saved, but its metrics are in the CSV. |
| `results/test_meta.npz` | Cell id, cycle number, true SOH and RUL for each of the 25,148 test cycles. |
| `results/labels_train_test.npz` | Training and test labels (used by the reference predictors). |
| `results/xai/xai_local.npz` | Signed attributions (N × task × region × feature) for the main 200-cycle sample and the stratified 208-cycle sample. |
| `results/baseline_seeds/` | LSTM and 1D-CNN with seeds 0–2: `C11_runs.csv` and per-run test predictions (Table 2). |
| `analysis/` | Analysis scripts (below). Each subfolder keeps its script together with the results it produced. |

## Reproducing the revision analyses (CPU, no GPU needed)

```bash
pip install -r requirements.txt
python analysis/revision_analysis.py          # Table 2 CIs + reference predictors, Table 3, Appendix A (Tables A.1-A.3)
python analysis/xai_summary.py                # Tables 5-6 shares, Fig. 4 example cycles
python analysis/rul_metrics/rul_metrics.py    # Table A.4 (add "$HUST_DATA" for the 80% facts in Section 3.2)
python analysis/xai_checks/summarize.py "$(pwd)/analysis"   # Tables A.7-A.8 and the intervals in Section 4.5
```

These scripts only use the saved predictions and attributions. Their output matches the values in the paper.

To recompute from raw data (requires the HUST download and the `amazon/chronos-t5-tiny` checkpoint from Hugging Face):

```bash
export HUST_DATA=/path/to/nsc7hnsg4s-2/our_data/our_data
python analysis/make_labels.py "$HUST_DATA"   # results/labels_train_test.npz
python analysis/run_xai_samples.py            # results/xai/xai_local.npz (about 5 min on CPU)

# additional analyses (CPU); each writes its results next to the script
python analysis/xgb_vi_features/xgb_vi_rich.py "$HUST_DATA"     # Table 4, XGBoost with 53 voltage/current features (~3 min)
python analysis/feature_cv/feature_cv.py "$HUST_DATA"            # Table 2 ridge row, Table A.5 grouped 5-fold CV (~10 min)
python analysis/protocol_checks/protocols.py "$HUST_DATA"        # Table A.6, discharge protocol of each cell
python analysis/protocol_checks/shortcut_tests.py "$HUST_DATA"   # Section 4.4 'Protocol recognition' (~7 min)
python analysis/xai_checks/xai_checks.py "$(pwd)/analysis" "$HUST_DATA"   # Section 4.5, Tables A.7-A.8 (~40 min)
```

`analysis/baseline_seeds/baseline_seeds_kaggle.py` is a self-contained Kaggle cell (GPU) that trains the LSTM and 1D-CNN with seeds 0–2; its outputs are in `results/baseline_seeds/`.

## Where each result in the paper comes from

| Paper | Source |
|---|---|
| Table 2 (proposed, XGBoost, reference predictors) | notebook cells 27, 34, 172; `analysis/revision_analysis.py` |
| Table 2 (LSTM, 1D-CNN, 3 seeds) | `notebooks/baseline_seeds_kaggle.ipynb`, `results/baseline_seeds/C11_runs.csv` |
| Table 2 (ridge regression) | `analysis/feature_cv/` |
| Table 3, Fig. 1 | notebook cell 172, `results/seed_ablation/` |
| Table 4 | notebook cells 164–168; richer-feature row: `analysis/xgb_vi_features/` |
| Section 4.4 protocol checks, Table A.6 | `analysis/protocol_checks/` |
| Tables 5–8, Figs. 2–4 | notebook cells 169–170, `analysis/run_xai_samples.py`, `analysis/xai_summary.py` |
| Section 4.5 stratified faithfulness, full-model occlusion, intervals; Tables A.7–A.8 | `analysis/xai_checks/` |
| Table 9, Fig. 5 | notebook cell 171 |
| Tables A.1–A.3 | `analysis/revision_analysis.py` |
| Table A.4 | `analysis/rul_metrics/` |
| Table A.5 | `analysis/feature_cv/` |

`analysis/common.py` rebuilds the model and the default Chronos tokenizer (MeanScaleUniformBins: mean-absolute scaling, 4,093 bins in [−15, 15], EOS appended and its embedding dropped). With `weights/best_v3_final.pt` it reproduces the saved predictions to within 1e-5 % SOH and 0.01 cycles RUL.

## Notebook cell map (1-based cell numbers, as referred to in the notebook comments)

| Cells | Purpose |
|---|---|
| 98–108 | Data preparation: 256-point resampling, battery-level split (Step 20), normalization (Steps 21–24) |
| 20 | Kaggle session setup (load Chronos-T5-Tiny, paths) |
| 26 | Precompute frozen Chronos embeddings of the capacity curve |
| 27 | Train the proposed model |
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

Training: Kaggle, NVIDIA Tesla T4, PyTorch, `chronos-forecasting`, XGBoost. The analysis scripts were checked with Python 3.13, PyTorch 2.11 (CPU), NumPy 2.3, pandas 3.0 and transformers 5.6; the additional analyses were run with Python 3.11, scikit-learn 1.9 and XGBoost 3.2.

## Second revision (December 2026)

The second revision added a voltage–current comparison with seeds, a Chronos ablation in that setting, a Chronos-only ablation, cross-model XAI on the stratified sample, and paired battery-level bootstrap tests. Table and figure numbers in this section refer to the second revised manuscript.

### New files

| Path | What it is |
|---|---|
| `notebooks/validation_seeds_kaggle.ipynb` | Kaggle notebook (Tesla T4), same code as `analysis/validation_seeds/kaggle_cell_C12.py`. Voltage–current setting (Chronos on the voltage curve, raw branch on current and voltage) for the proposed framework, LSTM and 1D-CNN, seeds 0–2; Chronos-only model on the capacity curve, seeds 0–2. Run log: `results/validation_seeds/kaggle_run.log`. |
| `notebooks/vi_chronos_ablation_kaggle.ipynb` | Kaggle notebook (Tesla T4), same code as `analysis/vi_chronos_ablation/kaggle_cell_C12b.py`. Voltage–current setting without Chronos features and with a randomly initialized Chronos encoder (`torch.manual_seed(123)`), seeds 0–2. Run log: `results/vi_chronos_ablation/kaggle_run.log`. |
| `notebooks/multitask_vs_singletask_kaggle.ipynb` | Kaggle notebook (Tesla T4), same code as `analysis/multitask/kaggle_cell_C17.py`: full model (multi-task) and SOH-only / RUL-only variants (loss and early stopping on one task), full input, seeds 0–2, identical code. Per-run metrics and predictions in `results/multitask/`, weights in `weights/multitask_seeds/`; `analysis/multitask/analyze_C17.py <results/multitask>` gives the paired bootstrap (`C17_results.json`; Table 4 lower part, Table A.9). Note: run it on a folder that also contains `test_meta.npz`. |
| `analysis/dataset_checks/` | Recomputes the dataset facts quoted in Sections 3.1–3.3 from the raw HUST files (`dataset_facts.py`, `steps_rates.py <HUST_DATA>`): cycle counts per split, discharge length, SOH clipping, last-cycle SOH, end capacity, RUL label, current steps and mean discharge rate. |
| `results/validation_seeds/`, `results/vi_chronos_ablation/` | `C12_runs.csv` / `C12b_runs.csv` (per-run metrics and epochs) and per-run test predictions, in the order of `results/test_meta.npz`. |
| `weights/vi_seeds/` | Weights of every seeded run in the two notebooks above. |
| `analysis/xai_crossmodel/` | Training-donor occlusion (same 10 donors) for the proposed model, LSTM and 1D-CNN on the stratified 208-cycle sample with cluster-bootstrap CIs (`xai_crossmodel_strat.py`, results `.json`/`.npz`); `shares_ci_xai_local.json` gives bootstrap CIs for `results/xai/xai_local.npz`. |
| `analysis/stats/paired_bootstrap.py` | Battery-level bootstrap CIs and paired differences of seed-averaged predictions (Tables 2, 3 and A.9); results in `paired_bootstrap.json`. |
| `analysis/figures/` | Figure scripts (`make_figures.py`: Figs. 1, 2, 4–7; `make_figures_results.py`: Figs. 3 and 8). They write files with the numbering of the scripts, which is mapped to the paper as script 1→2, 2→1, 3→4, 4→5, 5→6, 6→7, 7→8, 8→3. |

The analysis scripts of this revision were run on the authors' working folder, whose subfolders `C10`, `C11_baseline_seeds/out/REVISION/C11`, `C12_validation_seeds/out`, `C12b_vi_ablation/out` and `C13_xai_crossmodel` hold the same files as `results/seed_ablation`, `results/baseline_seeds`, `results/validation_seeds`, `results/vi_chronos_ablation` and `analysis/xai_crossmodel`; pass the folder that contains them as the first argument.

### Where each result of the second revision comes from

| Paper | Source |
|---|---|
| Table 2 (full input) | `results/seed_ablation/`, `results/baseline_seeds/`, `analysis/feature_cv/`, `analysis/revision_analysis.py`; CIs and paired tests `analysis/stats/` |
| Table 3, Fig. 3 (voltage–current setting) | `results/validation_seeds/`, `results/vi_chronos_ablation/`, `analysis/xgb_vi_features/`; paired tests `analysis/stats/` |
| Table 4, Fig. 4 (ablation, incl. Chronos only and multi-task vs single-task) | `results/seed_ablation/`, `results/validation_seeds/` (E3), `results/multitask/`, notebook cells 35–36 |
| Table 5 (partial windows) | notebook cells 164–168 |
| Tables 6–7, Figs. 5–7 (XAI) | `results/xai/xai_local.npz`, `analysis/xai_crossmodel/shares_ci_xai_local.json` |
| Tables 8–9 (attribution methods, deletion/insertion) | `analysis/xai_checks/` |
| Table 10, Fig. 8 (cross-model XAI) | `analysis/xai_crossmodel/` |
| Tables A.1–A.8 | as in the map above (`analysis/revision_analysis.py`, `rul_metrics/`, `feature_cv/`, `protocol_checks/`, `xai_checks/`) |
| Table A.9 (paired tests) | `analysis/stats/paired_bootstrap.json`, `analysis/multitask/C17_results.json` |
