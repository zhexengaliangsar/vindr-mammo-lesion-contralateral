# Box-supervised lesion scoring and contralateral comparison for breast-level BI-RADS assessment

Code for the paper "Box-Supervised Lesion Scoring and Contralateral Comparison for Breast-Level BI-RADS Assessment"
(A. Zhexengali and K. Iskakov). It covers data preparation, model training and evaluation on the public VinDr-Mammo
data set.

The paper compares two models on VinDr-Mammo v1.0.0 and fuses them:

* **LOCAL**: a DINOv2 ViT-S/14, fine-tuned on 224 x 224 px tiles with token labels taken from the radiologist boxes.
  The breast score is the mean over CC and MLO of the mean of the three highest tile logits.
* **CONTRA**: frozen DINOv2 ViT-B/14 tile features, a cross-attention predictor that estimates each tile feature from
  the opposite breast (trained without labels and cross-fitted), and a gated-attention head on the tile feature, the
  residual and its absolute value.
* **ABMIL** is the same head without residual and position encoding. **RANDREF** uses a randomly drawn breast of
  the cohort as reference. Two **grafting** variants add synthetic lesions blended into the woman's own opposite breast
  (`graft_own`) or into a breast of another woman (`graft_other`), each with a sham graft of healthy tissue.
* The fusion is the mean of the two standardised scores, with no fitted weights.

This is a research prototype. It is not a medical device and must not be used for clinical decisions.

## Repository structure

| Path | Content |
| --- | --- |
| `config.toml` | All hyperparameters, seeds and fixed choices |
| `boxcontra/dicom.py` | DICOM to 8-bit PNG at 0.15 mm per pixel |
| `boxcontra/cohort.py` | Quality control, partitions, cross-validation folds, copy-aware study sets, finding boxes |
| `boxcontra/tiles.py` | Breast foreground, tile grid, tile positions |
| `boxcontra/features.py` | DINOv2 loading, tile encoding, PCA |
| `boxcontra/duplicates.py` | Screen for near-identical studies, called copies (thumbnail RMS) |
| `boxcontra/predictor.py` | Contralateral predictor, residual, cross-fitting, random reference |
| `boxcontra/mil.py` | Tile bags, ABMIL, CONTRA and RANDREF heads, ordinal likelihood, training, cross-validation |
| `boxcontra/lesion_bank.py` | Crop bank: lesion crops, negative crops, graft/sham items |
| `boxcontra/local.py` | LOCAL model, token labels, augmentation, batch stream, training, breast scoring, sham audit |
| `boxcontra/stats.py` | AUROC, standardisation, fusion, study-cluster bootstrap |
| `boxcontra/cli.py`, `config.py`, `io.py` | Command-line arguments, configuration, file layout |
| `scripts/00_...` to `scripts/12_...` | Entry points, run in numerical order |

## Requirements

Python 3.12 and a CUDA GPU. All experiments ran on one laptop GPU with 8 GB of memory (NVIDIA GeForce RTX 5060
Laptop). Peak GPU memory was not recorded. Versions used:

```
torch 2.11.0 (CUDA 12.8)    numpy 2.5.4       pandas 3.1.2      scipy 1.18.1
scikit-learn 1.9.1          opencv-python-headless 5.1.0.95   Pillow 13.0.0
pydicom (only for the DICOM conversion), pylibjpeg, pylibjpeg-openjpeg, pylibjpeg-libjpeg
```

```
pip install -r requirements.txt
```

The DINOv2 weights are downloaded by `torch.hub` from the facebookresearch/dinov2 repository at the commit fixed in
`config.toml` into `<work>/torch_hub` (or the folder given with `--hub-dir`).

## Data access

VinDr-Mammo is available from PhysioNet (https://physionet.org/content/vindr-mammo/1.0.0/) to credentialed users
under the PhysioNet Restricted Health Data License and Data Use Agreement. Download the archive
`vindr-mammo-1.0.0.zip` there. This repository contains no images, annotations, identifiers, predictions,
checkpoints or feature caches, and the scripts write all derived data into a local working directory (`work/` by
default), which is excluded by `.gitignore`. Derived files such as the list of copied studies, the lesion bank and
the stored predictions contain study identifiers or image crops and must not be shared.

## Reproduction

Run the scripts from the repository root in this order. `--png-dir` is the PNG folder written by step 00, `--work`
the working directory. Times are those of the reported runs on the GPU above.

| Step | Command | Output | Time |
| --- | --- | --- | --- |
| 0 | `python scripts/00_convert_dicom.py --zip vindr-mammo-1.0.0.zip --out data/png` | PNGs, `image_sizes.csv`, annotation CSVs | not recorded |
| 1 | `python scripts/01_build_cohort.py --png-dir data/png` | `work/cohort.csv` | seconds |
| 2 | `python scripts/02_tiles_and_features.py --png-dir data/png` | `work/tiles.npz`, `work/features_vitb14.npy` | about 50 min |
| 3 | `python scripts/03_fit_pca.py` | `work/pca_vitb14.npz` | under 1 min |
| 4 | `python scripts/04_find_duplicates.py --png-dir data/png` | `work/duplicate_study_pairs.csv` | about 1 min |
| 5 | `python scripts/05_train_predictors.py` | `work/residuals/{contra,randref}.pt` | about 3 min per predictor, 6 predictors |
| 6 | `python scripts/06_cv_heads.py` | `work/cv/{abmil,contra,randref}.npy` | 3 to 4 min per model |
| 7 | `python scripts/07_build_lesion_bank.py --png-dir data/png` | `work/lesion_bank/` (14 GB) | about 7 min |
| 8 | `python scripts/08_cv_local.py --png-dir data/png --variant local --seed 0` | `work/cv/local/` | about 18 min per fold |
|   | same with `--variant local --seed 1`, `--variant graft_own --seed 0`, `--variant graft_other --seed 0` | | |
| 9 | `python scripts/09_test_heads.py` | `work/test/{abmil,contra,randref}_<seed>.npy` | a few minutes |
| 10 | `python scripts/10_test_local.py --png-dir data/png --target test` | `work/test/local_test_<seed>.npz` | about 20 min per seed |
| 11 | `python scripts/11_cv_stats.py --png-dir data/png` | `work/results/cv_stats.json` | a few minutes, CPU |
| 12 | `python scripts/12_test_stats.py --png-dir data/png` | `work/results/test_stats.json` | under a minute, CPU |

What each part of the paper needs:

* Dataset counts (Section IV-A): steps 1 and 4.
* Table I (cross-validated AUROC), the cross-validation text, the duplicate sensitivity analysis and Section V-C
  (grafting and sham audit): steps 1 to 8, then 11.
* Table II (test AUROC), the test text and the subgroups: steps 1 to 7, 9, 10, then 12.

## Results

Cross-validated AUROC on the development data (3,999 studies, 7,998 breasts, 395 positive), five folds, 95%
intervals from 2,000 study-cluster bootstrap replicates (Table I of the paper):

| Model | Fold-standardised (95% CI) | Raw pooled |
| --- | --- | --- |
| ABMIL | 0.850 (0.825 to 0.873) | 0.849 |
| RANDREF | 0.850 (0.827 to 0.873) | 0.847 |
| CONTRA | 0.867 (0.846 to 0.888) | 0.864 |
| LOCAL | 0.885 (0.865 to 0.903) | 0.880 |
| LOCAL+ABMIL | 0.885 (0.864 to 0.904) | - |
| LOCAL+RANDREF | 0.886 (0.867 to 0.906) | - |
| LOCAL+CONTRA | 0.895 (0.877 to 0.914) | - |

Test AUROC on the official test split (1,000 studies, 2,000 breasts, 99 positive) (Table II of the paper):

| Model | AUROC (95% CI) |
| --- | --- |
| ABMIL | 0.878 (0.838 to 0.914) |
| RANDREF | 0.890 (0.856 to 0.921) |
| CONTRA | 0.888 (0.850 to 0.925) |
| LOCAL | 0.920 (0.885 to 0.948) |
| LOCAL+ABMIL | 0.920 (0.883 to 0.951) |
| LOCAL+RANDREF | 0.923 (0.891 to 0.951) |
| LOCAL+CONTRA | 0.925 (0.891 to 0.954) |

| Comparison | Difference (95% CI) |
| --- | --- |
| LOCAL+CONTRA minus CONTRA | +0.037 (0.018 to 0.057) |
| LOCAL+CONTRA minus LOCAL | +0.005 (-0.007 to 0.018) |
| LOCAL+CONTRA minus (LOCAL+ABMIL) | +0.005 (-0.002 to 0.013) |
| LOCAL+CONTRA minus (LOCAL+RANDREF) | +0.002 (-0.006 to 0.010) |
| LOCAL minus ABMIL | +0.042 (0.015 to 0.071) |
| LOCAL minus CONTRA | +0.032 (0.004 to 0.062) |

## Notes on reproducibility

With the same software versions and GPU, the statistics scripts give the reported numbers from the stored
predictions, a rerun of one cross-validation fold of each head gives identical predictions, and a rerun of a
predictor gives identical residuals. Fine-tuning of LOCAL in bf16 on the GPU is not bitwise deterministic: two runs
with the same seed and the same batches give the same first step and then differ in the third decimal of the loss,
so retrained LOCAL models can differ slightly from the reported ones.

## Citation

```
@misc{zhexengali2026boxcontra,
  author = {Zhexengali, Angsar and Iskakov, Kazizat},
  title  = {Box-Supervised Lesion Scoring and Contralateral Comparison for Breast-Level {BI-RADS} Assessment},
  year   = {2026}
}
```

See also `CITATION.cff`. Please also cite VinDr-Mammo (Nguyen et al., Scientific Data 2023) and its PhysioNet record.

## Licence

MIT, see `LICENSE`. The licence covers the code only. The VinDr-Mammo data remain under the PhysioNet licence and
data use agreement.
