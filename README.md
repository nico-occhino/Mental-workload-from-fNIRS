# fNIRS-based Mental Workload Classification

Exam-ready PyTorch repository for **Project 20: fNIRS-based Mental Workload Classification with Leakage-Safe Deep Learning Models**.

The goal is to classify mental workload from the Tufts fNIRS2MW sliding-window data. The primary experiment is binary classification:

- original label `0` = 0-back = low workload -> class `0`
- original label `2` = 2-back = high workload -> class `1`

Optional multiclass support keeps labels `{0, 1, 2, 3}`.

## Dataset Format

Each CSV file is one subject, for example `sub_1.csv` or `sub_97.csv`. Subject IDs are read from the filename stem, so the code never assumes consecutive numbering.

Each CSV row is one timestep. Rows with the same `chunk` form one 30-second window. A valid window has shape:

```text
[150 timesteps, 8 fNIRS channels]
```

The 8 feature columns are:

```text
AB_I_O, AB_PHI_O, AB_I_DO, AB_PHI_DO,
CD_I_O, CD_PHI_O, CD_I_DO, CD_PHI_DO
```

The label is the n-back workload label: `0`, `1`, `2`, or `3`.

## Why Subject-Safe Splitting Matters

The dataset uses overlapping sliding windows. Randomly splitting windows would put highly correlated windows from the same subject into both train and test sets. That inflates performance and is scientifically invalid for the main result.

This repository therefore uses:

- **LOSO**: Leave-One-Subject-Out, the main protocol.
- **GroupKFold**: secondary protocol, using `subject_id` as the group.

Normalization is also leakage-safe. Mean and standard deviation are computed only on the training split inside each fold, then applied to validation and test.

## Models

Classical baselines:

- Logistic Regression on handcrafted features
- Random Forest on handcrafted features

Deep learning baselines:

- MLP: flatten `[150, 8]` into `[1200]`
- CNN1D: temporal convolutions over the 30-second signal
- EEGNet-style compact BCI model
- Transformer encoder: linear projection, positional encoding, self-attention, temporal pooling, classifier head

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the archive at:

```text
data/raw/size_30sec_150ts_stride_03ts.zip
```

The original zip may also live one folder above this repo. You can pass its path explicitly to the extraction script.

## Run Pipeline

Extract data:

```bash
python scripts/00_extract_data.py --zip-path ../size_30sec_150ts_stride_03ts.zip --output-dir data/extracted
```

Inspect data:

```bash
python scripts/01_inspect_data.py --data-dir data/extracted
```

Preprocess:

```bash
python scripts/02_preprocess_data.py --data-dir data/extracted --output-dir data/processed --task binary
```

Train sklearn baselines:

```bash
python scripts/03_train_sklearn_baselines.py --config configs/binary_sklearn.yaml --protocol loso
```

Train one deep model:

```bash
python scripts/04_train_deep_model.py --config configs/binary_transformer.yaml --protocol groupkfold
```

Run LOSO:

```bash
python scripts/05_run_loso.py --config configs/binary_transformer.yaml --model transformer
```

Run GroupKFold:

```bash
python scripts/06_run_groupkfold.py --config configs/binary_transformer.yaml --model transformer --n-splits 5
```

Make report figures:

```bash
python scripts/07_make_report_figures.py --results-dir results
```

## Debug Mode

For a fast smoke test, set this in a config:

```yaml
debug: true
max_folds: 2
epochs: 2
```

This keeps the method unchanged but limits the number of folds and epochs.

## Outputs

Metrics are saved under `results/metrics/`:

- `loso_<model>_subject_results.csv`
- `loso_<model>_summary.csv`
- `groupkfold_<model>_fold_results.csv`
- `groupkfold_<model>_summary.csv`
- `sklearn_baselines_summary.csv`
- split assignment CSVs for reproducibility
- per-fold normalization statistics

Figures are saved under `results/figures/`:

- confusion matrices
- training curves
- accuracy histograms
- comparative model plots
- per-subject accuracy barplots

Checkpoints are saved under `results/checkpoints/`.

## How to Interpret Results

Accuracy is computed per window/chunk, not per timestep. Each prediction corresponds to one 30-second fNIRS segment.

Balanced accuracy is often more meaningful than raw accuracy because subject-level folds can produce class imbalance. Confusion matrices show whether the model confuses low workload (`0-back`) and high workload (`2-back`). Per-subject accuracy is important because fNIRS has large subject variability.

## Kaggle and Colab Notes

The code automatically uses `cuda` when PyTorch sees a GPU. On Kaggle/Colab:

1. Upload or mount the zip.
2. Install requirements if needed.
3. Run extraction and preprocessing once.
4. Start with GroupKFold for shorter runtime.
5. Use LOSO for the main final result.

Increase `num_workers` only after verifying that the notebook environment handles multiprocessing cleanly.

## Limitations

- fNIRS is noisy and sensitive to motion and physiology.
- Subject variability is high.
- n-back labels are task proxies for mental workload, not direct cognitive-state measurements.
- Transformer models can overfit small biomedical datasets; dropout, weight decay, early stopping, and subject-safe validation are essential.

## Future Extensions

- Full multiclass classification over `0/1/2/3`
- Compare different window sizes and strides
- Add fairness audits if demographic metadata is available
- Domain adaptation or subject-specific fine-tuning
- Pretraining or contrastive learning on unlabeled windows

