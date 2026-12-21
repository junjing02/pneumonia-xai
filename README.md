# Pneumonia detection on chest X-rays with explainable AI

Binary classifier for chest X-rays (NORMAL vs PNEUMONIA). It compares three CNNs and uses Grad-CAM and LIME to check what the selected model looks at.

- Visual walkthrough: https://junjing02.github.io/pneumonia-xai/
- Full report (PDF): [report/XAI A3 S2191824.pdf](report/XAI%20A3%20S2191824.pdf)

## What it does

- Loads the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset and checks it for unreadable files and duplicates.
- Keeps the official test set aside, then re-splits train/validation by patient so the same patient is never in both.
- Trains three models under the same settings:
  - small CNN from scratch
  - VGG16 (ImageNet, last block fine-tuned)
  - DenseNet121 (ImageNet, last dense block fine-tuned)
- Picks the decision threshold on validation, then reports precision, recall, specificity, F1, ROC-AUC and confusion matrices on the test set.
- Explains the best model (chosen on validation) with:
  - **Grad-CAM**: per-case heatmaps, mean heatmaps by outcome, border vs lung-field masking check
  - **LIME**: superpixel explanations, stability across seeds
- Compares both methods: region overlap and a deletion test.

## Results

The results come from one full run on Google Colab with a Tesla T4 GPU. The test set has 624 images (390 PNEUMONIA, 234 NORMAL).

| Model | Threshold (from validation) | Test F1 (95% CI) | Recall | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| Small CNN | 0.46 | 0.875 (0.852–0.897) | 0.997 | 0.530 | 0.960 |
| **VGG16** | 0.21 | **0.886 (0.863–0.907)** | 0.997 | 0.577 | 0.976 |
| DenseNet121 | 0.39 | 0.871 (0.848–0.894) | 0.997 | 0.513 | 0.969 |
| All-PNEUMONIA baseline | – | 0.769 | 1.000 | 0.000 | 0.500 |

Key findings:

- All three models find 389 of the 390 PNEUMONIA images. They also call 42–49% of the NORMAL images PNEUMONIA.
- The validation F1 is 0.985–0.991, but the test F1 is 0.871–0.886. The models do not transfer well to the test folder.
- VGG16 has the highest validation F1 (0.991), so it is the model that the XAI methods explain.
- Grad-CAM puts the PNEUMONIA evidence on the mediastinum, the heart borders and the perihilar zones. False positives use the same central region. Some maps also show heat on image corners, shoulders and the "R" marker.
- LIME shows that clear lung fields count against PNEUMONIA. In all seven explained cases, background or edge superpixels are among the top five.
- The two methods agree only weakly (mean IoU of the top-20% regions is 0.27).
- Deletion test (lower is more faithful): Grad-CAM 0.842, LIME 0.867, random order 0.993. Both methods beat random on 20 of 20 images.
- When the image border or the image centre is set to black, the model calls almost every NORMAL image PNEUMONIA (specificity 0.034 and 0.000).

Conclusion: the model has high sensitivity, but its logic is only partly reasonable. It is not ready for clinical use. Use it only as a second reader under radiologist control, after external validation.

## Project layout

```
notebooks/pneumonia_xai.ipynb      main notebook
outputs/figures/                   saved plots and heatmaps
outputs/tables/                    metrics, split manifest, comparison tables
outputs/models/                    trained weights (not tracked, created on run)
docs/index.html                    project walkthrough page (GitHub Pages)
report/                            written report (PDF)
requirements.txt
```

## Running it

### Google Colab (recommended)

1. Open `notebooks/pneumonia_xai.ipynb` in Colab.
2. Runtime > Change runtime type > GPU.
3. Run all. Outputs are written to Google Drive under `MyDrive/pneumonia-xai/outputs/`.

### Local

```bash
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
cd notebooks
jupyter notebook pneumonia_xai.ipynb
```

- The dataset is downloaded with `kagglehub`. Outside Colab this needs Kaggle API credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`).
- Outputs go to `outputs/` in the repo.
- A GPU is strongly recommended. Training on CPU is slow.

### Re-running

Trained weights are saved after the first run and reused next time. Set `RETRAIN = True` in the config cell to train from scratch.

A full run on a Colab T4 GPU takes about 1.5 hours. Most of the time is model training.

## Reproducibility

- Fixed seed (42) for Python, NumPy and TensorFlow, with TensorFlow op determinism turned on where supported.
- The exact train/validation/test assignment of every image is saved to `outputs/tables/split_manifest.csv`.
- Library versions and GPU are saved to `outputs/tables/environment.json`.

## Data

Kermany, D., Zhang, K., & Goldbaum, M. (2018). Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification. Mendeley Data, v2. Distributed on Kaggle by Paul Mooney.

## Disclaimer

Research and learning project only. Not a medical device and not for clinical use.
