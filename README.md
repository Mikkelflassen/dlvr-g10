# Group 10: Finding melanomas in skin images

This is the code for our course project in Deep Learning for Visual Recognition at Aarhus University, autumn 2026. We classify ISIC 2020 skin images as benign or melanoma and test whether the usual tricks for unbalanced data help. The method and results are in the report.

## What is in this repo

```
src/         the Python code (data, training, losses, models, evaluation)
configs/     the settings for each experiment
notebooks/   the Colab notebooks we ran
splits/      our fixed train/test splits and the duplicate checks
results/     runs/     the grid (E0 to E6)
             tuning/   our tests of settings and augmentation
             m12/      the extension
             test/     the final models on the test set
report/      make_report_figs.py, which draws the figures in the report
requirements.txt  the Python packages
```

Each run has its own folder with config.json (the settings), history.csv (one row per epoch) and preds.csv (the predictions). We kept the predictions and not the trained models, so every score in the report is computed from preds.csv.

## How we worked

We trained in Google Colab for the GPU and used this GitHub repository as the shared place for code and results. Each notebook started by cloning or pulling the repo, then downloaded the images from Kaggle. After a run it committed the new run folder and pushed it to GitHub. That way everyone in the group, on different machines and Colab sessions, always had the same code and every finished run, and nothing was lost when Colab stopped a session.

| Notebook | What it does |
|---|---|
| G10_run | Trains one run |
| G10_grid | Trains all grid runs |
| G10_e2_sampling | Tests the sampling share for E2 |
| G10_isic2019_check | Removes duplicates from ISIC 2019 |
| G10_panderm | PanDerm as a frozen network |
| G10_m12 | The extension |
| G10_test | The final models and the test set |
| G10_analysis | Tables for the grid |

The training notebooks need our GitHub access and Kaggle keys, so they will not run from the zip alone. To check the results, nothing has to be trained:

- notebooks/G10_analysis.ipynb builds the grid tables (no GPU or images needed).
- results/test/summary.md has the test set scores.
- `python report/make_report_figs.py . figures` draws the report figures from results/ (needs torch and torchmetrics).

## The data

The images are not in the repo.

| Data | Where |
|---|---|
| ISIC 2020, 256 px | [cdeotte/jpeg-melanoma-256x256](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-256x256) |
| ISIC 2020, 384 px | [cdeotte/jpeg-melanoma-384x384](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-384x384) |
| ISIC 2019, 256 px | [cdeotte/jpeg-isic2019-256x256](https://www.kaggle.com/datasets/cdeotte/jpeg-isic2019-256x256) |
| PanDerm_Base weights | [Link from the PanDerm README](https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB) |

```
kaggle datasets download -d cdeotte/jpeg-melanoma-256x256
```

## Sources

A comment in the code names the source wherever we used code from others. Comments like "# Written with AI (Claude)." mark the parts we wrote with AI.

| Where | Source | Licence |
|-------|--------|---------|
| models.py; the training loop and augmentation base in train.py and data.py | S. Chilamkurthy, [Transfer Learning for Computer Vision Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) ([code](https://github.com/pytorch/tutorials/blob/main/beginner_source/transfer_learning_tutorial.py)) | BSD-3-Clause |
| ISICDataset, set_seed, val_epoch and predict, fold handling, best epoch by AUROC, augmentation steps geo to cutout (operations and strengths) | Ha, Liu & Liu (2020), [ISIC 2020 1st-place solution](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution), [paper](https://arxiv.org/abs/2010.05351) | MIT |
| ece in eval.py | G. Pleiss, [temperature_scaling](https://github.com/gpleiss/temperature_scaling/blob/master/temperature_scaling.py), code for Guo et al. (2017) | MIT |
| Balanced sampler weights in data.py | ptrblck, PyTorch forum, [How to handle imbalanced classes](https://discuss.pytorch.org/t/how-to-handle-imbalanced-classes/11264) | forum post |
| Metadata features and network in meta.py; reading ISIC 2019 in isic2019.py | Ha, Liu & Liu (2020), same repository (get_meta_data, Effnet_Melanoma, get_df) | MIT |
| Model definition, weight loading, layer-wise learning rates and cosine schedule in panderm.py | Yan et al. (2025), [PanDerm](https://github.com/SiyuanYan1/PanDerm); parts build on [BEiT](https://github.com/microsoft/unilm/tree/master/beit) | CC-BY-NC-ND 4.0 (PanDerm), MIT (BEiT) |
| auc_stage in train.py | [LibAUC tutorial](https://github.com/Optimization-AI/LibAUC/blob/main/examples/02_v140_Optimizing_AUROC_with_ResNet20_on_Imbalanced_CIFAR10.ipynb) | MIT |

Comments such as "# Based on lab 2" or "# See also lecture 6, Code 5" point to the labs and lecture notes of [Deep Learning for Visual Recognition 2026](https://github.com/klaverhenrik/Deep-Learning-for-Visual-Recognition-2026).
