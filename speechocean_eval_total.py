"""
SpeechOcean762 Evaluation (Regression / Total Score)
====================================================
Evaluates the ML pronunciation-assessment pipeline against SpeechOcean762
total scores (0-10) using regression models.

Workflow
--------
1.  Load   scores.json  (human-rated total score)
2.  Parse  test/wav.scp  to build utterance-id → absolute WAV path mapping.
3.  For each utterance: run feature-extraction + ML pipeline (Regression).
4.  Compute evaluation metrics:
       • Pearson / Spearman correlation
       • MAE / RMSE / MSE / R2
5.  Persist results and figures.
"""

import sys
import warnings
import logging
import os
import json
import csv
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.pipeline import Pipeline
from parselmouth.praat import run_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

def _except_hook(exctype, value, tb):
    logging.error(f"Error: {exctype.__name__}: {value}", exc_info=(exctype, value, tb))
sys.excepthook = _except_hook

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Root of the Speechat project
PATHY = os.path.dirname(os.path.abspath(__file__))

# SpeechOcean762 root directory
SPEECHOCEAN_DIR = os.path.join(
    PATHY, "dataset", "audioFiles", "speechocean762"
)

# Which split to evaluate on  ("test"  |  "train"  |  "all")
SPLIT = "test"

# Maximum number of utterances to process (None = no limit)
MAX_UTTERANCES = 2500

# Parallelism
NUM_WORKERS = min(4, max(1, (os.cpu_count() or 4) - 1))

# Output directory
OUTPUT_DIR = os.path.join(PATHY, "evaluation_results", "speechocean762_regression")

# Praat / model paths  (mirror of batch_assessment.py)
PA00 = os.path.join(PATHY, "dataset", "audioFiles")
PA8  = os.path.join(PATHY, "dataset", "essen", "MLTRNL.praat")

# Regression Models
MODELS = [
    ("CART", "CART_reg_model.sav"),
    ("KNN",  "KNN_reg_model.sav"),
    ("LR",   "LR_reg_model.sav"), # Ridge
    ("SVM",  "SVM_reg_model.sav"), # SVR
    ("RF",   "RF_reg_model.sav"),
    ("GB",   "GB_reg_model.sav"),
    ("ETC",  "ETC_reg_model.sav"),
    ("STACK", "STACK_reg_model.sav"),
]

FEATURE_NAMES = [
    "avepauseduratin", "avelongpause", "speakingtot", "avenumberofwords",
    "articulationrate", "inpro", "f1norm", "mr", "q25", "q50", "q75", "std",
    "fmax", "fmin", "vowelinx1", "vowelinx2", "formantmean", "formantstd",
    "nuofwrds", "npause", "ins", "fillerratio", "xx", "xxx", "totsco",
    "xxban", "speakingrate",
]

REDUCED_NAMES = [
    "avepauseduratin", "avelongpause", "speakingtot", "articulationrate", "mr",
    "q50", "std", "fmax", "fmin", "vowelinx2", "formantmean", "formantstd",
    "ins", "xxx",
]

FEATURES_FOR_ML = [n for n in REDUCED_NAMES if n != "xxx"]


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction + prediction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(audio_path):
    # Ensure intermediate directories exist for Praat script usage if needed
    wav_dir = os.path.dirname(audio_path)
    
    objects = run_file(PA8, -20, 2, 0.3, "yes", audio_path, PA00, 80, 400, 0.01,
                       capture_output=True)
    z1 = str(objects[1]).strip().split()

    raw_dict = {}
    for i, name in enumerate(FEATURE_NAMES):
        val = z1[i] if i < len(z1) else "?"
        if name in ["xx", "xxx", "xxban"]:
             raw_dict[name] = val if val != "?" else "N/A"
             continue

        try:
            raw_dict[name] = float(val) if val != "?" else float("nan")
        except ValueError:
            raw_dict[name] = float("nan")

    array = np.array([[raw_dict.get(n, float("nan")) for n in FEATURES_FOR_ML]], dtype=float)
    
    # Preprocessing (Log Transform same as training)
    array = np.where(array <= 0, 1e-3, array)
    array = np.log(array)
    array = np.nan_to_num(array, nan=0.0, posinf=1e3, neginf=-1e3)
    
    # 13 features expected by model (minus xxx)
    x = array[:, 0:13]
    return x, raw_dict


def load_models(model_dir):
    loaded = []
    for short_name, model_file in MODELS:
        path = os.path.join(model_dir, model_file)
        try:
            with open(path, "rb") as f:
                model = pickle.load(f)
                loaded.append((short_name, model))
                logging.info(f"Loaded model {short_name} from {path}")
        except Exception as e:
            logging.warning(f"Could not load model {short_name} ({path}): {e}")
    return loaded

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Loop
# ─────────────────────────────────────────────────────────────────────────────

def process_file(utt_id, wav_path, score_data, models):
    """
    Process a single file: extract features -> predict with all models -> return results.
    """
    try:
        x, raw_dict = extract_features(wav_path)
        
        # Ground truth
        gt_total = score_data.get('total', 0)
        
        results = {
            "utt_id": utt_id,
            "ground_truth": gt_total,
            # Praat extracted total score (often inaccurate but good baseline)
            "praat_totsco": raw_dict.get("totsco", 0) 
        }
        
        # Predictions
        for name, model in models:
            try:
                # Regressor returns float
                if hasattr(model, 'predict'):
                    pred = model.predict(x)[0]
                else:
                    pred = 0.0
                results[name] = float(pred)
            except Exception as e:
                results[name] = 0.0
                
        return results
        
    except Exception as e:
        logging.error(f"Failed processing {utt_id}: {e}")
        return None

def main():
    if len(sys.argv) > 1:
        model_dir = sys.argv[1]
    else:
        # Default to where training script outputs
        model_dir = os.path.join(PATHY, "..", "output", "models_reg")
        
    logging.info(f"Loading models from {model_dir}")
    loaded_models = load_models(model_dir)
    
    if not loaded_models:
        logging.error("No models loaded. Exiting.")
        return

    # Load Metadata
    scores_path = os.path.join(SPEECHOCEAN_DIR, "resource", "scores.json")
    wav_scp_path = os.path.join(SPEECHOCEAN_DIR, SPLIT, "wav.scp")
    
    with open(scores_path, "r", encoding="utf-8") as f:
        scores_data = json.load(f)
        
    to_process = []
    with open(wav_scp_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                utt = parts[0]
                path = os.path.join(SPEECHOCEAN_DIR, parts[1])
                if utt in scores_data:
                    to_process.append((utt, path, scores_data[utt]))
                    
    if MAX_UTTERANCES:
        to_process = to_process[:MAX_UTTERANCES]
        
    logging.info(f"Evaluating on {len(to_process)} utterances from '{SPLIT}' split.")
    
    # Run evaluation
    results = []
    # Sequential for simplicity unless huge
    for item in to_process:
        res = process_file(item[0], item[1], item[2], loaded_models)
        if res:
            results.append(res)
            if len(results) % 50 == 0:
                logging.info(f"Processed {len(results)} files...")

    # Analysis
    df = pd.DataFrame(results)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUTPUT_DIR, "eval_results.csv"), index=False)
    
    logging.info("\nEvaluation Results (Regression):")
    logging.info(f"{'Model':<10} {'RMSE':<10} {'MAE':<10} {'Pearson':<10} {'Spearman':<10} {'R2 Score':<10}")
    logging.info("-" * 70)

    metrics = []
    
    for name, _ in loaded_models:
        y_true = df["ground_truth"]
        y_pred = df[name]
        
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        p_corr, _ = pearsonr(y_true, y_pred)
        s_corr, _ = spearmanr(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        logging.info(f"{name:<10} {rmse:.4f}     {mae:.4f}     {p_corr:.4f}      {s_corr:.4f}      {r2:.4f}")

        metrics.append({
            "Model": name, "RMSE": rmse, "MAE": mae, "Pearson": p_corr, "Spearman": s_corr, "R2": r2
        })
        
        # Plot Scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([0, 10], [0, 10], 'r--')
        plt.xlabel("Ground Truth Score")
        plt.ylabel("Predicted Score")
        plt.title(f"{name} Predictions (RMSE={rmse:.2f})")
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_DIR, f"scatter_{name}.png"))
        plt.close()

    # Save metrics summary
    pd.DataFrame(metrics).to_csv(os.path.join(OUTPUT_DIR, "metrics_summary.csv"), index=False)
    logging.info(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

