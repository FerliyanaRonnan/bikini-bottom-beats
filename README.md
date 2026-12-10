# 🎵 Bikini Bottom Beats
BiLSTM gated fusion of audio (Librosa) and visual (CLIP) features for song structure segmentation, with MC Dropout uncertainty and robustness tests.

**Multimodal music structure segmentation for animated videos: adaptive audio–visual fusion with uncertainty quantification.**
A case study on 15 SpongeBob SquarePants song videos.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM-ee4c2c)
![Colab](https://img.shields.io/badge/Runs%20on-Google%20Colab-f9ab00)
![Status](https://img.shields.io/badge/Status-Exploratory-lightgrey)

> Course project for Artificial Intelligence (Odd Semester 2026/2027), Data Science Program, Universitas Negeri Surabaya.

---

## ❓ The Question

When a video has both sound and picture, does using **both** help us find the structure of a song (intro, verse, chorus, bridge, ...) better than using **audio alone**?

We **test** this instead of assuming it, and we report what we find, including the negative results.

## 🧩 What This Project Does

- Splits each video into **2-second windows** (0.5 s hop) and extracts audio and visual features.
- Builds a labeled multimodal dataset (**7,725 windows, 69 features, 20 songs in 16 unique groups**).
- Compares **7 models**: two baselines, audio-only, visual-only, early fusion, late fusion, and a **gated fusion BiLSTM** with two heads (structure + boundary).
- Adds a control model where visual features are **shuffled**, to check whether vision really helps.
- Quantifies uncertainty with **MC Dropout** and **temperature scaling**.
- Tests **robustness** by switching off one modality at test time.

## 🔬 Pipeline

```
Raw MP4 videos
   → inventory & audit
   → audio (22.05 kHz mono) + frames (CLIP at ~2 fps, motion at ~8 fps)
   → 2 s windows, 0.5 s hop
   → audio features (Librosa) + visual features (CLIP ViT-B/32, optical flow, frame diff, scene cuts)
   → split compilation videos into songs, group duplicate songs
   → 2-annotator labeling + adjudication
   → group-aware CV (StratifiedGroupKFold, per song)
   → B0 (Foote, Random Forest) | M1 audio | M2 visual | M3 early | M4 late | M5 gated
   → boundary detection (peak picking) + MC Dropout + temperature scaling
   → evaluation, ablation, robustness, error analysis
```

### Features

| Modality | What we extract |
|---|---|
| Audio | MFCC, chroma, spectral contrast, centroid, bandwidth, rolloff, flatness, RMS, ZCR, onset, local tempo, Foote novelty |
| Visual | Frozen CLIP ViT-B/32 embeddings (PCA inside each fold), optical flow (Farnebäck), frame difference, brightness/color, scene cuts |

### Labels

`intro` · `verse` · `chorus` · `bridge` · `instrumental` · `outro` · `non_music`
(`silence` was merged into `non_music` because it appeared only once.)

## 📊 Results

5-fold group cross-validation (split by song) × 5 seeds. Numbers come straight from the notebook run.

| Model | Macro-F1 | Boundary F1 (±3 s) | WindowDiff ↓ |
|---|---|---|---|
| B0 Foote (no labels) | n/a | **0.478** | **0.448** |
| B0 Random Forest | **0.217** | 0.214 | 0.577 |
| M1 Audio only | 0.199 | 0.311 | 0.604 |
| M2 Visual only | 0.161 | 0.327 | 0.676 |
| M3 Early fusion | 0.212 | 0.312 | 0.597 |
| M4 Late fusion | 0.215 | 0.335 | 0.607 |
| M5 Gated fusion | 0.207 | 0.324 | 0.606 |
| M5 Gated, visual shuffled | 0.201 | 0.305 | 0.585 |

### Key findings

1. **Audio beats visual.** Visual-only is clearly worse than audio-only (paired difference ≈ −0.057 macro-F1 per song, Wilcoxon p = 0.001).
2. **Gated fusion did not help.** Gated vs. audio-only: −0.015 (95% CI includes 0, p = 0.898). The Random Forest baseline scored highest on macro-F1.
3. **Visual benefit is not proven.** Gated fusion (0.207) vs. shuffled-visual control (0.201) is a tiny gap with a CI that includes 0.
4. **The gate barely adapts.** Mean audio weight is 0.508 (std 0.026), almost always about 50/50.
5. **Audio matters most under failure.** Switching off audio drops gated fusion by 0.080 macro-F1, switching off visual by 0.055.
6. **Uncertainty is informative but not sharp.** On the best model, the 10% most uncertain predictions are wrong 67.4% of the time, versus 57.0% overall (AUROC entropy → error = 0.665).
7. **Most errors go to `non_music`.** The largest confusion is `verse` predicted as `non_music`, because `non_music` makes up 42.7% of windows.

## ⚠️ Limitations

- Only **16 unique songs**, so statistical power is low and results are **exploratory**.
- Overlapping windows are not independent.
- Labels are subjective. Window-level agreement is high (Cohen's κ = 0.895), but boundary agreement between annotators is low (Boundary F1 ≈ 0.3).
- **Labels are still provisional:** the final adjudicated file is not ready, so the current run uses the first annotator's labels. Numbers may change after adjudication.
- One domain only (SpongeBob animation), and no lyrics or text modality.

## 🚀 How to Run

The notebook is built for **Google Colab** with Google Drive.

1. Open `SpongeBob_Multimodal_Music_Structure_Segmentation.ipynb` in Colab (a GPU helps for CLIP).
2. Prepare the project folder on Drive:

   ```
   SPONGEBOB_AI_FINAL_PROJECT/
   ├── data/
   │   ├── raw/          # your .mp4 files (not included, see below)
   │   ├── annotations/  # annotator_01.csv, annotator_02.csv, adjudicated_annotations.csv
   │   ├── interim/      # feature cache (auto)
   │   ├── metadata/     # inventory, feature dictionary (auto)
   │   └── processed/    # final datasets (auto)
   └── outputs/          # results per experiment (auto)
   ```

3. In the config cell, set `PROJECT_ROOT`, `MEMBER`, and the dataset settings (`SONG_CUTS`, `GROUP_MAP`, `MERGE_MAP`).
4. Run cells top to bottom. Feature extraction is cached and resumable.
5. When final labels are ready, set `PROVISIONAL_GT = False` for the final report.

**Main dependencies:** `librosa`, `opencv-python`, `torch`, `transformers` (CLIP), `scikit-learn`, `scipy`, `pandas`, `numpy`, `seaborn`, `matplotlib`, and `ffmpeg`.

## 🗂 Data Notice

The source videos are **copyrighted** (SpongeBob SquarePants © Viacom / Nickelodeon) and are **not included** in this repository. Only our own code, annotations, and derived features should be shared. You need to provide your own videos to reproduce the results.

## 👥 Team

| Member | Focus |
|---|---|
| **Ferliyana Ronnan** | Modeling & experiments: gated fusion, uncertainty, ablation, robustness, evaluation, error analysis |
| **Arzha Dwi Ananda Anhar Wijaya** | Dataset inventory, audio/visual feature extraction, preprocessing, EDA, annotation (annotator 1) |
| **Pandu Sakti Weldiansah** | References & theory, annotation (annotator 2), Cohen's kappa, conclusions |
| **Fahmi Nafiandika Saputra** | Pipeline diagram, baselines (B0), documentation, presentation & video |

## 📄 License

Released for educational purposes. Add a `LICENSE` file of your choice (e.g. MIT) before publishing.
