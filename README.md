[![GitHub stars](https://img.shields.io/github/stars/Shahabks/Speechat?style=flat-square)](https://github.com/Shahabks/Speechat/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/Shahabks/Speechat?style=flat-square&color=blueviolet)](https://github.com/Shahabks/Speechat/network/members)

# Speechat: Spoken Language Assessment

Speechat takes real-time streams or recorded speech to extract prosodic features, perform feature engineering, and assess spoken language proficiency. It uses `parselmouth` (Praat) for acoustic feature extraction and `scikit-learn` for machine learning.

![image](https://user-images.githubusercontent.com/27753966/98312800-cf583a80-2015-11eb-9ecb-99658ecabdbb.png)

## 💾 Dataset Setup (SpeechOcean762)

This project uses the **SpeechOcean762** dataset for training and evaluation.

1.  **Download** the dataset from the official GitHub: [https://github.com/jimbozhang/speechocean762](https://github.com/jimbozhang/speechocean762)
2.  **Extract** the contents into `Speechat/dataset/audioFiles/` so the structure looks like this:
    ```text
    Speechat/
    └── dataset/
        └── audioFiles/
            └── speechocean762/
                ├── resource/
                │   └── scores.json
                ├── train/
                │   └── wav.scp
                └── test/
                    └── wav.scp
    ```

## 🚀 Quick Start

### 1. Assessment (Inference)
To assess a single file or a batch of files using trained models:

```bash
# Evaluate a batch of files (defined in the script)
python Speechat/batch_assessment.py

# Evaluate a single file
python -m Speechat.spokenlanguageassessment --file path/to/audio.wav
```

### 2. Explainability
To visualize why a model gave a specific score (using SHAP values):
```bash
python -m Speechat.explain_prediction --file path/to/audio.wav
```

---

## 🧠 Model Training (SpeechOcean762)

The system supports training on the SpeechOcean762 dataset.

### Classification Models (CEFR Levels)
Trains models to predict CEFR levels (A1, A2, B1, B2, C).
*   **Script:** `train_speechocean.py`
*   **Features:** Uses `StratifiedKFold` and `RandomOverSampler` to handle class imbalance.

```bash
# Train classification models
python train_speechocean.py --output_dir output/models
```

### Regression Models (Total Score 0-10)
Trains models to predict the exact score on a 0-10 scale.
*   **Script:** `train_speechocean_total.py`
*   **Handling Skewness:** The dataset is heavily skewed towards scores 7-9. The script automatically handles this by:
    1.  Binning the continuous target variable.
    2.  Applying `RandomOverSampler` to balance the bins.
    3.  Training regressors on the balanced distribution.

```bash
# Train regression models
python train_speechocean_total.py --output_dir output/models_reg
```

---

## 📊 Evaluation

### Evaluate Regression Models
Calculates RMSE, MAE, Pearson/Spearman correlation, and **R² Score** on the test set.

```bash
# Evaluate models in output/models_reg
python Speechat/speechocean_eval_total.py output/models_reg
```

**Key Metrics:**
*   **RMSE:** Root Mean Square Error (lower is better).
*   **R² Score:** Coefficient of determination.
    *   `> 0.6`: Excellent
    *   `0.3 - 0.4`: Acceptable for prosody-only models.
    *   `< 0.0`: Model performs worse than random guessing.

### Evaluate Classification Models
Generates confusion matrices and CEFR accuracy reports.

```bash
python Speechat/speechocean_eval.py
```

---

## 📂 Project Structure

*   **`Speechat/`**: Core logic and assessment scripts.
    *   `batch_assessment.py`: Batch inference pipeline.
    *   `speechocean_eval.py`: Classification evaluation.
    *   `speechocean_eval_total.py`: Regression evaluation.
*   **`dataset/`**: Contains Praat scripts (`MLTRNL.praat`) and headers.
*   **`output/`**: Default location for trained models.
    *   `models/`: Classification models (`KNN_model.sav`, etc.).
    *   `models_reg/`: Regression models (`GB_reg_model.sav`, etc.).

## 🛠 Dependencies

*   Python 3.8+
*   `parselmouth` (Praat interface)
*   `scikit-learn`
*   `imbalanced-learn` (for `RandomOverSampler`, `SMOTE`)
*   `pandas`, `numpy`, `scipy`
*   `shap` (for explainability)

For detailed architecture notes, see `AGENTS.md`.
