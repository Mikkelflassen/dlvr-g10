# Group 10: Finding melanomas in skin images

This is our course project in Deep Learning for Visual Recognition at Aarhus University, autumn 2026.

## The project

We train a network to find melanomas in the ISIC 2020 images. Only 1.8% of the images show a melanoma, so the data are very unbalanced. Our question is whether the usual tricks for unbalanced data make the network better, or whether they only move the threshold.

The project has three parts. First, the grid: we compare plain BCE with three tricks on a ResNet-18, both frozen and fine-tuned, on 5 folds (40 runs). We added E5 and E6 later. Second, the extension (M12): the tricks helped very little, so we tried to improve the network itself. Third, the test set (M13): at the end we tested three models one time on our locked test set.

## Results

Our main score is AUPRC. Random guessing gives 0.018. Unless we say otherwise, a number is the mean over the 5 held-out folds with full fine-tuning.

We count a change as helping only if its mean AUPRC is above the base and it is better than the base on at least 4 of the 5 folds.

| Setup | Mean AUPRC | Folds better than the base | Helps? |
|---|---|---|---|
| E0: plain BCE (the base) | 0.159 | | |
| E1: weighted loss | 0.149 | 2 of 5 | no |
| E2: balanced sampling | 0.158 | 3 of 5 | no |
| E3: focal loss | 0.165 | 2 of 5 | no |
| E5: balanced sampling + focal loss | 0.149 | 2 of 5 | no |
| E6: BCE, then AUC-margin loss | 0.169 | 4 of 5 | yes, a little |
| 384 px images | 0.163 | 3 of 5 | no |
| EfficientNet-B0 | 0.169 | 2 of 5 | no |
| ResNet-18 + ISIC 2019 in training | 0.206 | 4 of 5 | yes |
| PanDerm, frozen | 0.184 | 4 of 5 | yes |
| PanDerm, frozen, + ISIC 2019 | 0.176 | 3 of 5 | no |
| PanDerm, fine-tuned | 0.264 | 5 of 5 | yes |
| PanDerm, fine-tuned, + ISIC 2019 | 0.322 | 5 of 5 | yes, our best |
| PanDerm, fine-tuned, + ISIC 2019 + age, sex, body site | 0.317 | 5 of 5 | yes |

The tricks mostly moved the threshold. The largest gains came from adding real extra melanomas and from a network pretrained on skin images.

We scored the test set (4,630 images, 82 melanomas) one time:

| Model | AUPRC (95% interval) | AUROC (95% interval) | Melanomas found | False alarms |
|---|---|---|---|---|
| PanDerm, fine-tuned, + ISIC 2019 | 0.291 (0.197 to 0.394) | 0.936 (0.914 to 0.954) | 71 of 82 | 561 |
| E6: BCE, then AUC-margin loss | 0.187 (0.113 to 0.289) | 0.883 (0.845 to 0.915) | 61 of 82 | 958 |
| E0: plain BCE | 0.154 (0.092 to 0.237) | 0.870 (0.829 to 0.905) | 62 of 82 | 1,002 |

More details are in results/test/summary.md.

## Our decisions

### Data and splits

- We use 256 px images. The resized dataset is 792 MB, so we could download it in each Colab session. The full dataset is about 108 GB.
- All images of one patient stay in the same split. Otherwise the network could learn to recognise the person instead of the lesion.
- We locked 14% of the data as a test set from the start. This gives us one fair test at the end, and the test set played no part in any choice.
- Inner validation is 20% of the training folds. We need some data to choose the best epoch and the settings on, and this is that data.
- The inner split is saved in a file, because a newer scikit-learn version gave a different split with the same seed.

### How we score

- AUPRC is our main score. Only 1.8% of the images are melanomas, so always answering benign already gives 98% accuracy. AUPRC shows whether the melanomas are ranked high.
- We also report how many false alarms it takes to find 50% and 80% of the melanomas. This number is easy to understand and needs no threshold.
- We wrote down the rule for when a change helps before we saw any results. The differences are small and the folds vary a lot, so the rule kept us from picking whatever looked good.
- We save predictions, not models. Models take a lot of space, and from the predictions we can compute any metric later without training again.

### Training

- We use ResNet-18 because it is small and fast enough for 40 runs.
- We run every trick both frozen and fully fine-tuned, because Kang et al. found that these tricks mostly affect the last layer.
- We train for 8 epochs. A 12-epoch pilot on fold 0 was not better. We deleted that run together with the other pilots on 5 October, so it now exists only in the git history.
- We keep the epoch with the best inner validation AUROC. Each setup has its own loss, so the loss values cannot be compared.
- We use the "light" augmentation. Without augmentation, the network memorised its training images. The augmented versions all scored close to each other. "light" was best on both folds, and it leaves the colour alone, which matters for melanoma. We stopped there, since more tests would not have told the versions apart.

### The tricks

- E1 uses pos_weight 21. A higher weight finds more melanomas but also gives more false alarms. We kept raising it as long as each extra melanoma cost at most about 10 false alarms. Going from 15 to 21 cost about 7 false alarms per extra melanoma, and going from 21 to 27 cost about 19.
- E2 uses 15% malignant images per batch. On every fold, 15% and 20% were among the 3 best shares, and 15% gave the fewest false alarms. With high shares, each melanoma is repeated many times and the network memorises them. We did not test 16 to 19%, so that we could get started on the grid.
- E3 uses focal loss with gamma 2 and no alpha. Alpha only shifted the scores and lowered AUPRC, and it overlaps with E1.
- E5 combines E2 and E3 to see if they help together. They did not.
- E6 uses an AUC-margin loss. Since the tricks only moved the threshold, we tried a loss that rewards good ranking. It gave a small gain.

### The extension

- We changed one thing at a time, so we can see what caused each difference. The base is E0, because E5 did not pass our rule.
- We tried 384 px images and EfficientNet-B0, since the ISIC 2020 winners used larger images and this network family. Neither passed our rule.
- We added ISIC 2019 because E2 only repeats the melanomas we already have, and we wanted new real ones. We use it for training only, so the numbers stay comparable. Only melanoma counts as 1, since ISIC 2020 labels only melanoma as malignant.
- Before using ISIC 2019, we removed duplicates. If the same photo were in both training and test, our results would look better than they are. The check removed 1,601 images. We set the limit loose on purpose, because the only cost is losing a few training images.
- PanDerm was pretrained on skin images instead of ImageNet. We tried the frozen version first because it is cheap, and fine-tuned it when it passed.
- We also scored without the Queensland and Sydney images, since they may have been in PanDerm's pretraining. Leaving them out did not change the winner.
- The winners used age, sex and body site, so we tried them too. We left out images per patient and file size, because they reveal which dataset an image comes from. The metadata did not improve our best model.
- We did not try patient context ("ugly duckling"). The challenge organisers found that it did not improve results (Kurtansky et al.).
- To see whether 8 epochs was too short, we ran 50 epochs on fold 0. Colab stopped the run after 29. By epoch 24 the network fitted its training images perfectly, while inner validation had peaked at epoch 10. The held-out AUPRC was 0.309, lower than the 0.333 of our 8-epoch run, so longer training was not worth it.

### The test set

- We tested only three models: our best model, the baseline (E0), and E6, which was the only loss or sampling change that passed our rule.
- The final models are trained on all dev images, and we keep the last epoch, because there is no validation data left to pick an epoch with. In the fold runs the best epoch was 5 to 7.
- We set the threshold to find 80% of the melanomas, because the goal is to catch most of them. "Find 80%" carried over from inner validation (74 to 86% found), but "best F1" did not (15 to 44%).

### Known limits

- We chose the best model on the held-out folds, so 0.322 is somewhat too high. The fair number is the test score, 0.291.
- Each run uses one seed, because we did not have GPU time for more. The small differences between the tricks could be noise.
- We did not tune the learning rates. From the start we used 1e-3 for frozen and 1e-4 for full fine-tuning, and for PanDerm its own value scaled to our batch size.
- E6 trains longer: 4 extra epochs, 12 in total.
- There are duplicates inside ISIC 2020. We built the hash check after the grid, for ISIC 2019. Across our splits it found 32 pairs with the same hash, all benign, and 7 of them involve the test set. The scores stay the same when we remove those 7 test images.

## How we worked

All code was in one GitHub repository, and we trained in Google Colab for the GPU. A notebook pulled the latest code from GitHub and pushed the results back when a run finished. Colab stops often, so this way we never lost a finished run, and each run is saved together with its settings.

Within a run we made choices on inner validation only. We compared setups on the held-out folds, and we used the test set one time at the end (see results/test/protocol.md).

## The setups

| Name | What it does | Setting |
|---|---|---|
| E0 | Plain BCE | |
| E0b | E0 with a tuned threshold | no new training |
| E1 | BCE with pos_weight | 21 |
| E2 | Balanced sampling | 15% malignant per batch |
| E3 | Focal loss | gamma 2, no alpha |
| E5 | E2 and E3 together | as above |
| E6 | BCE, then AUC-margin loss | 8 + 4 epochs |

Every setup uses ResNet-18 pretrained on ImageNet, 8 epochs, batch size 64 and the "light" augmentation.

## What is in this repo

```
notebooks/   the notebooks we ran in Colab
src/         the Python code
configs/     the settings for each run
splits/      our fixed splits
results/     runs/     the grid
             tuning/   our tests of settings and augmentation
             m12/      the extension
             test/     the final models, scores and protocol
             results.csv  scores of E0-E3
report/      make_report_figs.py, the script that makes the figures of the report
requirements.txt  the Python packages
```

Each run folder has config.json (settings), history.csv (one row per epoch) and preds.csv (predictions).

## The data

The images are not in the repo. You can download them here:

| Data | Where |
|---|---|
| ISIC 2020, 256 px | [cdeotte/jpeg-melanoma-256x256](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-256x256) |
| ISIC 2020, 384 px | [cdeotte/jpeg-melanoma-384x384](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-384x384) |
| ISIC 2019, 256 px | [cdeotte/jpeg-isic2019-256x256](https://www.kaggle.com/datasets/cdeotte/jpeg-isic2019-256x256) |
| PanDerm_Base weights | [Link from the PanDerm README](https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB) |

```
kaggle datasets download -d cdeotte/jpeg-melanoma-256x256
```

## How to check our work

You do not need to train anything, because every result is saved in results/.

- notebooks/G10_analysis.ipynb builds the grid tables. Start Jupyter from the notebooks folder. It needs no GPU and no images.
- The test set scores are in results/test/summary.md.
- The command below builds the report figures from results/. It needs torch and torchmetrics installed, but no GPU or images.

```
python report/make_report_figs.py . figures
```

The other notebooks show how we did the training. They depend on our GitHub repository, so they cannot run from these files alone.

| Notebook | What it does |
|---|---|
| G10_run | Trains one run |
| G10_e2_sampling | Finds the sampling share for E2 |
| G10_grid | Trains all grid runs |
| G10_analysis | Tables for the grid |
| G10_isic2019_check | Removes duplicates from ISIC 2019 |
| G10_panderm | PanDerm as a frozen network |
| G10_m12 | The extension |
| G10_test | The final models and the test set |

## Sources

When we use code from others, a comment in the code names the source. The full list is below. Comments like "# Written with AI (Claude)." mark the more complex parts that we wrote with AI.

### Code we adapted

| Where | Source | Licence |
|-------|--------|---------|
| models.py; the training loop and augmentation base in train.py and data.py | S. Chilamkurthy, [Transfer Learning for Computer Vision Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) ([code](https://github.com/pytorch/tutorials/blob/main/beginner_source/transfer_learning_tutorial.py)) | BSD-3-Clause |
| ISICDataset, set_seed, val_epoch and predict, fold handling, best epoch by AUROC, augmentation steps geo to cutout (operations and strengths) | Ha, Liu & Liu (2020), [ISIC 2020 1st-place solution](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution), [paper](https://arxiv.org/abs/2010.05351) | MIT |
| ece in eval.py | G. Pleiss, [temperature_scaling](https://github.com/gpleiss/temperature_scaling/blob/master/temperature_scaling.py), code for Guo et al. (2017) | MIT |
| Balanced sampler weights in data.py | ptrblck, PyTorch forum, [How to handle imbalanced classes](https://discuss.pytorch.org/t/how-to-handle-imbalanced-classes/11264) | forum post |
| Metadata features and network in meta.py; reading ISIC 2019 in isic2019.py | Ha, Liu & Liu (2020), same repository (get_meta_data, Effnet_Melanoma, get_df) | MIT |
| Model definition, weight loading, layer-wise learning rates and cosine schedule in panderm.py | Yan et al. (2025), [PanDerm](https://github.com/SiyuanYan1/PanDerm); parts build on [BEiT](https://github.com/microsoft/unilm/tree/master/beit) | CC-BY-NC-ND 4.0 (PanDerm), MIT (BEiT) |
| auc_stage in train.py | [LibAUC tutorial](https://github.com/Optimization-AI/LibAUC/blob/main/examples/02_v140_Optimizing_AUROC_with_ResNet20_on_Imbalanced_CIFAR10.ipynb) | MIT |

### Course material

Comments such as "# Based on lab 2" or "# See also lecture 6, Code 5" point to the labs and lecture notes of [Deep Learning for Visual Recognition 2026](https://github.com/klaverhenrik/Deep-Learning-for-Visual-Recognition-2026). We used them for the training loop (lecture 2, Lab 2), BCE loss (lectures 2 and 3), ResNet-18 transfer learning (lectures 4 and 7), the Dataset pattern and the duplicate check (Lab 3), metrics (bonus lecture, week 4), optimisers, schedules, augmentation and best-epoch saving (lecture 6, Lab 7), the loss on clean training images (Lab 7), the plots in the report (Lab 4a), focal loss (lecture 8) and checkpoints (Lab 6).

### Libraries we call directly

| What | Function |
|------|----------|
| Focal loss (E3) | [torchvision.ops.sigmoid_focal_loss](https://github.com/pytorch/vision/blob/main/torchvision/ops/focal_loss.py) |
| Weighted BCE (E1) | [torch.nn.BCEWithLogitsLoss(pos_weight=...)](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) |
| Balanced sampling (E2) | [torch.utils.data.WeightedRandomSampler](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler) |
| Inner validation split | [sklearn.model_selection.StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) |
| Threshold tuning | [sklearn.metrics.precision_recall_curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html) |
| AUROC, AUPRC, recall, precision, F1 | [sklearn.metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) |
| AUC-margin loss (E6) | [LibAUC](https://libauc.org) AUCMLoss and PESG |
| Duplicate check | [imagehash](https://github.com/JohannesBuchner/imagehash) phash |
| Mixed precision | [torch.autocast and torch.amp.GradScaler](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) |
| Image download | [Kaggle API](https://www.kaggle.com/docs/api) |

### Methods and workflow

- RandAugment: Cubuk et al. (2020), [arXiv:1909.13719](https://arxiv.org/abs/1909.13719); [torchvision.transforms.RandAugment](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.RandAugment.html).
- Cutout: DeVries & Taylor (2017), [arXiv:1708.04552](https://arxiv.org/abs/1708.04552).
- Focal loss: Lin et al. (2017), [arXiv:1708.02002](https://arxiv.org/abs/1708.02002). Focal loss and calibration: Mukhoti et al. (2020), [arXiv:2002.09437](https://arxiv.org/abs/2002.09437).
- Deep AUC maximisation: Yuan et al. (2021), [arXiv:2012.03173](https://arxiv.org/abs/2012.03173). PanDerm: Yan et al. (2025), [arXiv:2410.15038](https://arxiv.org/abs/2410.15038).
- Tricks act on the classifier, progressive sampling: Kang et al. (2020), [arXiv:1910.09217](https://arxiv.org/abs/1910.09217).
- Patient context in ISIC 2020: Kurtansky et al., results of the 2020 SIIM-ISIC challenge.
- Patient-level bootstrap: Efron & Tibshirani (1993), An Introduction to the Bootstrap; Field & Welsh (2007), [doi:10.1111/j.1467-9868.2007.00593.x](https://doi.org/10.1111/j.1467-9868.2007.00593.x).
- Expected calibration error: Guo et al. (2017), [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).
- ResNet: He et al. (2016), [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). Adam: Kingma & Ba (2015), [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
- Dataset: Rotemberg et al. (2021), [doi:10.1038/s41597-021-00815-z](https://doi.org/10.1038/s41597-021-00815-z); 256×256 version by C. Deotte, [jpeg-melanoma-256x256](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-256x256).
- Patient-grouped folds on ISIC 2020: C. Deotte, [Triple Stratified KFold](https://www.kaggle.com/code/cdeotte/triple-stratified-kfold-with-tfrecords).
- Separate data for model selection and for the final estimate (inner validation, held-out fold, locked test set): Cawley & Talbot (2010), [JMLR 11](https://jmlr.org/papers/v11/cawley10a.html).
- Fixed seeds, a simple baseline first, one change at a time, evaluating on the whole validation set: A. Karpathy (2019), [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
