# CNN-Trans: Fundus Image Classification

A PyTorch implementation of the parallel dual-branch network described in *CNN-Trans model: A parallel dual-branch network for fundus image classification* (Liu et al., 2024), with Grad-CAM, ViT attention maps and a Gradio web app.

It classifies colour fundus photographs as **Cataract, Diabetes (diabetic retinopathy), Glaucoma or Normal**. A 7-class ODIR-5K mode is included in the code; no results are reported for it here.

> ⚠️ Research and education only. This is not a medical device and must not be used for diagnosis.

![Gradio app](assets/gradio_example_1.png)

## Architecture

```
Fundus image → crop black border → resize 224×224
   ├─ Xception → Coordinate Attention → LSTM (1280) ─┐
   └─ ViT-B/16 → class token (768) ──────────────────┴─ concat → Dense 512 → Dropout 0.5 → Softmax
```

## Results (4 classes)

Held-out test set of 844 images, single stratified 70/10/20 split.

**Accuracy: 94.67%** · **Macro F1: 94.61%**

| Class | Precision | Sensitivity | Specificity | F1 | Images |
|---|---|---|---|---|---|
| Cataract | 97.09 | 96.15 | 99.06 | 96.62 | 208 |
| Diabetes | 99.09 | 99.09 | 99.68 | 99.09 | 220 |
| Glaucoma | 88.21 | 93.03 | 96.11 | 90.56 | 201 |
| Normal | 94.17 | 90.23 | 98.09 | 92.16 | 215 |

All values are percentages. Most errors are between Glaucoma and Normal.

<img src="assets/confusion_matrix.png" alt="Confusion matrix" width="550">

The paper reports 94.72% on this task using 5-fold cross-validation. The protocols differ, so the two figures are not a strict comparison.

## Quick start

| Platform | Notebook |
|---|---|
| Google Colab | [`cnn_trans_fundus_colab.ipynb`](notebooks/cnn_trans_fundus_colab.ipynb) |
| Kaggle | [`cnn_trans_fundus_kaggle.ipynb`](notebooks/cnn_trans_fundus_kaggle.ipynb) |

**Colab:** select a T4 GPU runtime, then *Run all*. The dataset downloads through `kagglehub`, and the model is saved to Google Drive.

**Kaggle:** enable GPU and Internet, add the dataset as an input, then *Run All*.

Set `MODE` to `"4class"` or `"7class"` in the config cell. The last cell launches the Gradio app.

## Datasets

The data is not included in this repository.

- 4 classes: [Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
- 7 classes: [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k)

## Training setup

| Setting | Value |
|---|---|
| Optimizer | AdamW with one-cycle schedule |
| Learning rate | 3e-5 (pretrained backbones), 3e-4 (new layers) |
| Batch size | 32 |
| Epochs | up to 12, early stopping on validation macro F1 |
| Loss | class-weighted cross-entropy, label smoothing 0.05 |
| Augmentation (training only) | flips, rotation, brightness and contrast |
| Test time | horizontal-flip averaging |

## Explainability

![Grad-CAM and ViT attention](assets/explainability.png)

The ViT attention highlights the optic disc in the glaucoma example. Several other maps highlight image corners or areas outside the retina, so these visualisations should not be read as lesion localisation.

## Web app

Upload a fundus photo to see class scores, the preprocessed image and both heatmaps.

![Gradio prediction](assets/gradio_example_2.png)

The screenshots show model output only; the correct labels of these two images have not been verified. Scores are not calibrated probabilities.

## Limitations

- The model always picks one of its trained classes, even for other diseases or non-fundus images.
- The 4-class dataset has no patient IDs and mixes image sources, so the test score may be optimistic.
- There is no external or clinical validation.
- Heatmaps suggest the model may partly rely on image artefacts.

## Repository structure

```
├── README.md
├── assets/       # figures used in this README
└── notebooks/    # Colab and Kaggle versions
```

## Reference

S. Liu, W. Wang, L. Deng, H. Xu, "CNN-Trans model: A parallel dual-branch network for fundus image classification," *Biomedical Signal Processing and Control*, 96, 106621, 2024. https://doi.org/10.1016/j.bspc.2024.106621

This is an independent implementation and is not affiliated with the authors.
