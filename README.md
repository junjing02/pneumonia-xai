# Pneumonia detection on chest X-rays with explainable AI

Binary classifier for chest X-rays (NORMAL vs PNEUMONIA). It compares three CNNs and uses Grad-CAM and LIME to check what the selected model looks at.

Visual walkthrough: https://junjing02.github.io/pneumonia-xai/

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

## Project layout

```
notebooks/pneumonia_xai.ipynb      main notebook
outputs/figures/                   saved plots and heatmaps
outputs/tables/                    metrics, split manifest, comparison tables
outputs/models/                    trained weights (not tracked, created on run)
docs/index.html                    project walkthrough page (GitHub Pages)
report/                            write-up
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

## Reproducibility

- Fixed seed (42) for Python, NumPy and TensorFlow, with TensorFlow op determinism turned on where supported.
- The exact train/validation/test assignment of every image is saved to `outputs/tables/split_manifest.csv`.
- Library versions and GPU are saved to `outputs/tables/environment.json`.

## Data

Kermany, D., Zhang, K., & Goldbaum, M. (2018). Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification. Mendeley Data, v2. Distributed on Kaggle by Paul Mooney.

## Disclaimer

Research and learning project only. Not a medical device and not for clinical use.
