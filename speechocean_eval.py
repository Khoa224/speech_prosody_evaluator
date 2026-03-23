"""
SpeechOcean762 Evaluation
=========================
Evaluates the ML pronunciation-assessment pipeline against SpeechOcean762
ground-truth human ratings.

Workflow
--------
1.  Load   scores.json  (human-rated scores: accuracy, fluency, completeness,
                          prosodic, total  – all on a 0-10 scale)
2.  Parse  test/wav.scp  to build utterance-id → absolute WAV path mapping.
           (set SPLIT = "train" to evaluate on the training split instead)
3.  For each utterance: run the same feature-extraction + Praat + ML pipeline
           used in batch_assessment.py.
4.  Align model predictions with ground-truth, compute evaluation metrics:
       • Pearson / Spearman correlation
       • MAE / RMSE between numeric representations
       • CEFR classification accuracy, macro-F1, per-class metrics
       • Confusion matrix
       • Per-score-dimension (accuracy / fluency / completeness / prosodic) correlation
5.  Persist results to OUTPUT_DIR and generate publication-quality figures.

Key outputs
-----------
  speechocean_eval_results.csv  – per-utterance ground-truth + predictions
  speechocean_eval_report.json  – aggregated metric report
  speechocean_eval_plots.png    – main evaluation figures
  speechocean_confusion.png     – per-model confusion matrices
"""

import sys
import warnings
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

def _except_hook(exctype, value, tb):
    logging.error(f"Error: {exctype.__name__}: {value}", exc_info=(exctype, value, tb))
sys.excepthook = _except_hook

if not sys.warnoptions:
    warnings.simplefilter("ignore")
    warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

import os
import json
import csv
import pickle
import time
import itertools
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
    classification_report, confusion_matrix, accuracy_score,
    f1_score, mean_absolute_error
)
from sklearn.pipeline import Pipeline
from parselmouth.praat import run_file

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  – adjust paths / options here
# ─────────────────────────────────────────────────────────────────────────────

# Root of the Speechat project
PATHY = r"D:\work\IDE\PyCharm\test_myprosody\Speechat"

# SpeechOcean762 root directory
SPEECHOCEAN_DIR = os.path.join(
    PATHY, "dataset", "audioFiles", "speechocean762"
)

# Which split to evaluate on  ("test"  |  "train"  |  "all")
SPLIT = "test"

# Maximum number of utterances to process (None = no limit; useful for quick testing)
MAX_UTTERANCES = 2500   # e.g. 50 for a smoke-test

# Parallelism (1 = sequential, easier for debugging)
NUM_WORKERS = min(4, max(1, (os.cpu_count() or 4) - 1))
SUBMIT_AHEAD = NUM_WORKERS * 8

# Output directory
OUTPUT_DIR = os.path.join(PATHY, "evaluation_results", "speechocean762")

# Praat / model paths  (mirror of batch_assessment.py)
PA00 = PATHY + "/dataset/audioFiles/"
PA8  = PATHY + "/dataset/essen/MLTRNL.praat"
PA9  = PATHY + "/dataset/essen/myspsolution.praat"

MODELS = [
    ("CART", "CART_model.sav"),
    ("KNN",  "KNN_model.sav"),
    ("LDA",  "LDA_model.sav"),
    ("LR",   "LR_model.sav"),
    ("NB",   "NB_model.sav"),
    ("SVM",  "SVN_model.sav"),
    ("RF",   "RF_model.sav"),
    ("GB",   "GB_model.sav"),
    ("ETC",  "ETC_model.sav"),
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

# CEFR ordering (lowercase to match model classes_)
CEFR_ORDER = ["a", "a1", "a2", "b1", "b2", "c"]

CEFR_COLORS = {
    "a":  "#c0392b",
    "a1": "#e74c3c", "a2": "#e67e22", "b1": "#f1c40f",
    "b2": "#2ecc71", "c":  "#3498db",
}

# Map SpeechOcean integer total score (0-10) → CEFR label
def score_to_cefr(score: float) -> str:
    """Convert a SpeechOcean 0-10 total score to the nearest CEFR label."""
    if score <= 1.666:   return "a"
    if score <= 3.333:   return "a1"
    if score <= 5.0:     return "a2"
    if score <= 6.666:   return "b1"
    if score <= 8.333:   return "b2"
    return "c"

def map_q_to_cefr(val) -> str:
    """Map Praat 'q' (xxx) value to CEFR label."""
    try:
        q = float(val)
    except (ValueError, TypeError):
        return "N/A"
    
    # Matches logic in MLTRNL.praat
    if abs(q - 4)    < 0.1: return "c"
    if abs(q - 3.5)  < 0.1: return "b2"
    if abs(q - 3)    < 0.1: return "b1"
    if abs(q - 2)    < 0.1: return "a2"
    if abs(q - 1.16) < 0.1: return "a1"
    if abs(q - 1)    < 0.1: return "a"
    return "N/A"

def map_xx_to_cefr(val) -> str:
    """Map Praat 'xx' (xxban) score to CEFR label."""
    try:
        xx = float(val)
    except (ValueError, TypeError):
        return "N/A"

    # Matches logic in MLTRNL.praat
    if xx >= 25: return "c"
    if xx >= 20: return "b2"
    if xx >= 16: return "b1"
    if xx >= 10: return "a2"
    return "a1"

# ─────────────────────────────────────────────────────────────────────────────
# Scaler + model loading  (identical to batch_assessment.py)
# ─────────────────────────────────────────────────────────────────────────────

def _load_scaler():
    essen_dir  = os.path.join(PATHY, "dataset", "essen", "models")
    scaler_sav = os.path.join(essen_dir, "scaler.sav")
    stats_path = os.path.join(essen_dir, "feature_stats.json")

    if os.path.exists(scaler_sav):
        try:
            with open(scaler_sav, "rb") as f:
                scaler = pickle.load(f)
            return scaler.transform
        except Exception as e:
            logging.warning(f"Could not load scaler.sav – {e}")

    if os.path.exists(stats_path):
        try:
            with open(stats_path) as f:
                s = json.load(f)
            if "scaler_mean" in s and "scaler_std" in s:
                mean = np.array(s["scaler_mean"])
                std  = np.array(s["scaler_std"])
                std  = np.where(std == 0, 1.0, std)
                return lambda x: (x - mean) / std
            if "min" in s and "max" in s:
                feat_min = np.array(s["min"])
                feat_max = np.array(s["max"])
                feat_rng = np.where(feat_max - feat_min == 0, 1.0, feat_max - feat_min)
                margin   = feat_rng * 0.10
                return lambda x: np.clip(x, feat_min - margin, feat_max + margin)
        except Exception as e:
            logging.warning(f"Could not read feature_stats.json – {e}")

    logging.warning("No scaler found – features will not be scaled.")
    return None


_SCALER_TRANSFORM = _load_scaler()
_LOADED_MODELS    = None


def _get_models():
    global _LOADED_MODELS
    if _LOADED_MODELS is None:
        _LOADED_MODELS = []
        for short_name, model_file in MODELS:
            path = os.path.join(PATHY, "dataset", "essen", "models", model_file)
            try:
                with open(path, "rb") as f:
                    model = pickle.load(f)
                    _LOADED_MODELS.append((short_name, model))
                    logging.info(f"Loaded model {short_name} from {path}")
            except Exception as e:
                logging.warning(f"Could not load model {short_name}: {e}")
    return _LOADED_MODELS


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction + prediction  (mirrors batch_assessment.py)
# ─────────────────────────────────────────────────────────────────────────────

def _combined_praat_score(sound, sourcerun, path):
    objects  = run_file(sourcerun, -20, 2, 0.3, "yes", sound, path, 80, 400, 0.01,
                        capture_output=True)
    z1       = str(objects[1]).strip().split()
    pron     = float(z1[14]) * 100
    z4       = float(z1[7])
    if   z4 >  97 and z4 <= 114: gend = "Male / no emotion"
    elif z4 > 114 and z4 <= 135: gend = "Male / reading"
    elif z4 > 135 and z4 <= 163: gend = "Male / passionate"
    elif z4 > 163 and z4 <= 197: gend = "Female / no emotion"
    elif z4 > 197 and z4 <= 226: gend = "Female / reading"
    elif z4 > 226 and z4 <= 245: gend = "Female / passionate"
    else:                         gend = "Unknown"
    return pron, gend


def extract_features(audio_path):
    objects = run_file(PA8, -20, 2, 0.3, "yes", audio_path, PA00, 80, 400, 0.01,
                       capture_output=True)
    z1 = str(objects[1]).strip().split()

    raw_dict = {}
    for i, name in enumerate(FEATURE_NAMES):
        val = z1[i] if i < len(z1) else "?"
        
        # Preserve string labels for these columns
        if name in ["xx", "xxx", "xxban"]:
             raw_dict[name] = val if val != "?" else "N/A"
             continue

        try:
            raw_dict[name] = float(val) if val != "?" else float("nan")
        except ValueError:
            raw_dict[name] = float("nan")

    array = np.array([[raw_dict.get(n, float("nan")) for n in FEATURES_FOR_ML]], dtype=float)
    
    # REPLACED PowerTransformer (Yeo-Johnson) with np.log
    # Matches inference pipeline (spokenlanguageassessment.py) and train_speechocean.py logic
    # avepauseduratin=0 is physically possible (no pauses), but log(0) is -inf.
    # We use 1e-3 (1ms) as a floor, resulting in log(1e-3) = -6.9.
    array = np.where(array <= 0, 1e-3, array)
    array = np.log(array)
    array = np.nan_to_num(array, nan=0.0, posinf=1e3, neginf=-1e3)
    
    x = array[:, 0:13]
    # Scaling is now handled in predict_all_models to support both Pipelines and raw models
    return x, raw_dict


def predict_all_models(x):
    # Pre-compute scaled version for non-pipeline models (legacy)
    x_scaled = x
    if _SCALER_TRANSFORM is not None:
        try:
            x_scaled = _SCALER_TRANSFORM(x)
        except Exception:
            x_scaled = x

    results = []
    for short_name, model in _get_models():
        try:
            # If the model is a Pipeline (e.g. from train_speechocean.py), it has an internal scaler.
            # If it's a raw classifier (legacy), we must provisionally scale the input.
            if isinstance(model, Pipeline):
                input_x = x
            else:
                input_x = x_scaled

            pred  = model.predict(input_x)[0]
            probs = None
            if hasattr(model, "predict_proba"):
                try:
                    p = model.predict_proba(input_x)[0]
                    if hasattr(model, "classes_"):
                        probs = dict(zip(model.classes_, p))
                except Exception:
                    pass
            results.append((short_name, pred, probs))
        except Exception:
            pass
    return results


def ensemble_vote(model_results):
    votes = defaultdict(int)
    for _, pred, _ in model_results:
        votes[pred] += 1
    total  = sum(votes.values())
    winner = max(votes, key=votes.get)
    return winner, (votes[winner] / total) * 100


# ─────────────────────────────────────────────────────────────────────────────
# Per-file worker  (module-level so it is picklable by ProcessPoolExecutor)
# ─────────────────────────────────────────────────────────────────────────────

def _process_file_worker(utt_id_wav_tuple):
    """
    Process a single utterance.
    Input : (utt_id, absolute_wav_path)
    Output: dict with prediction results (no ground-truth here).
    """
    utt_id, wav_path = utt_id_wav_tuple
    row = {"utt_id": utt_id, "wav_path": wav_path, "status": "ok"}

    try:
        pron, gend = _combined_praat_score(wav_path, PA9, PA00)
        row["pronunciation_score"] = round(pron, 2)
        row["gender_mood"]         = gend
    except Exception as e:
        row["status"] = "error"
        row["error"]  = f"praat_score: {e}"
        return row

    try:
        x, raw = extract_features(wav_path)
        for k, v in raw.items():
            row[f"raw_{k}"] = v
    except Exception as e:
        row["status"] = "error"
        row["error"]  = f"features: {e}"
        return row

    model_results = predict_all_models(x)
    for short_name, pred, probs in model_results:
        row[f"pred_{short_name}"] = pred
        if probs:
            for cls, p in probs.items():
                row[f"prob_{short_name}_{cls}"] = round(p, 4)

    if model_results:
        winner, conf = ensemble_vote(model_results)
        row["ensemble_prediction"]  = winner
        row["ensemble_confidence"]  = round(conf, 1)
    else:
        row["ensemble_prediction"] = "N/A"

    return row


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_scores(speechocean_dir: str) -> dict:
    """Return dict {utt_id: {accuracy, completeness, fluency, prosodic, total, text}}."""
    scores_path = os.path.join(speechocean_dir, "resource", "scores.json")
    with open(scores_path, encoding="utf-8") as f:
        raw = json.load(f)
    cleaned = {}
    for utt_id, entry in raw.items():
        cleaned[utt_id] = {
            "so_accuracy":     entry.get("accuracy",     None),
            "so_completeness": entry.get("completeness", None),
            "so_fluency":      entry.get("fluency",      None),
            "so_prosodic":     entry.get("prosodic",     None),
            "so_total":        entry.get("total",        None),
            "so_text":         entry.get("text",         ""),
        }
    return cleaned


def load_wav_scp(speechocean_dir: str, split: str) -> dict:
    """
    Parse wav.scp for the given split and return
    {utt_id: absolute_wav_path}.
    """
    scp_paths = []
    if split == "all":
        scp_paths = [
            os.path.join(speechocean_dir, "test",  "wav.scp"),
            os.path.join(speechocean_dir, "train", "wav.scp"),
        ]
    else:
        scp_paths = [os.path.join(speechocean_dir, split, "wav.scp")]

    utt2wav = {}
    for scp_path in scp_paths:
        if not os.path.exists(scp_path):
            logging.warning(f"wav.scp not found: {scp_path}")
            continue
        with open(scp_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                utt_id, rel_path = parts[0], parts[1]
                # rel_path is relative to speechocean_dir (e.g. WAVE/SPEAKER0001/xxx.WAV)
                abs_path = os.path.join(speechocean_dir, rel_path)
                utt2wav[utt_id] = abs_path
    return utt2wav


def load_speaker_meta(speechocean_dir: str, split: str) -> pd.DataFrame:
    """Load spk2gender and spk2age metadata; return merged DataFrame."""
    frames = []
    for s in (["test", "train"] if split == "all" else [split]):
        base = os.path.join(speechocean_dir, s)
        # utt2spk
        utt2spk = {}
        utt2spk_path = os.path.join(base, "utt2spk")
        if os.path.exists(utt2spk_path):
            with open(utt2spk_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        utt2spk[parts[0]] = parts[1]
        # spk2gender
        spk2gender = {}
        g_path = os.path.join(base, "spk2gender")
        if os.path.exists(g_path):
            with open(g_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        spk2gender[parts[0]] = parts[1]
        # spk2age
        spk2age = {}
        a_path = os.path.join(base, "spk2age")
        if os.path.exists(a_path):
            with open(a_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        try:
                            spk2age[parts[0]] = int(parts[1])
                        except ValueError:
                            pass
        rows = []
        for utt_id, spk_id in utt2spk.items():
            rows.append({
                "utt_id":  utt_id,
                "spk_id":  spk_id,
                "gender":  spk2gender.get(spk_id, "unknown"),
                "age":     spk2age.get(spk_id, None),
            })
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Batch processing with resume support
# ─────────────────────────────────────────────────────────────────────────────

def _print_progress(idx, total, start_time):
    elapsed = time.time() - start_time
    speed   = idx / elapsed if elapsed > 0 else 0
    eta     = (total - idx) / speed if speed > 0 else 0
    filled  = int(20 * idx / total)
    bar     = "█" * filled + "░" * (20 - filled)
    print(f"\r  [{bar}] {idx}/{total}  {speed:.2f} utt/s  ETA {eta:.0f}s   ",
          end="", flush=True)


def run_assessment(utt2wav: dict, out_csv: str) -> pd.DataFrame:
    """
    Run the assessment pipeline over all utterances in utt2wav.
    Results are streamed row-by-row to out_csv (resume-aware).
    Returns a DataFrame of all rows (read back from CSV at the end).
    """
    # --- resume: skip already done ------------------------------------------
    already_done: set = set()
    if os.path.exists(out_csv):
        try:
            done_df      = pd.read_csv(out_csv, usecols=["utt_id"],
                                       dtype={"utt_id": str})
            already_done = set(done_df["utt_id"].dropna().tolist())
            if already_done:
                logging.info(f"Resuming – {len(already_done)} utterances already in CSV.")
        except Exception:
            pass

    items = [(uid, p) for uid, p in utt2wav.items() if uid not in already_done]
    total = len(utt2wav)

    logging.info(f"Total utterances : {total}")
    logging.info(f"To process       : {len(items)}")
    logging.info(f"Workers          : {NUM_WORKERS}")

    open_mode    = "a" if already_done else "w"
    write_header = not bool(already_done)
    processed    = len(already_done)
    start_time   = time.time()

    # Determine fieldnames dynamically from first model probe
    # (mirrors batch_assessment._csv_fieldnames)
    base_fields = ["utt_id", "wav_path", "status", "error",
                   "pronunciation_score", "gender_mood",
                   "ensemble_prediction", "ensemble_confidence"]
    pred_fields = [f"pred_{n}" for n, _ in MODELS]
    prob_fields = []
    for short_name, model in _get_models():
        if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
            prob_fields += [f"prob_{short_name}_{c}" for c in model.classes_]
    raw_fields  = [f"raw_{n}" for n in FEATURE_NAMES]
    fieldnames  = base_fields + pred_fields + prob_fields + raw_fields

    with open(out_csv, open_mode, newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        if not items:
            logging.info("Nothing to process.")
        elif NUM_WORKERS <= 1:
            for item in items:
                processed += 1
                row = _process_file_worker(item)
                writer.writerow(row)
                f_out.flush()
                _print_progress(processed, total, start_time)
        else:
            item_iter = iter(items)
            futures   = {}
            with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
                for item in itertools.islice(item_iter, SUBMIT_AHEAD):
                    futures[executor.submit(_process_file_worker, item)] = item

                while futures:
                    done_fut = next(as_completed(futures))
                    item     = futures.pop(done_fut)
                    processed += 1
                    try:
                        row = done_fut.result()
                    except Exception as e:
                        row = {"utt_id": item[0], "wav_path": item[1],
                               "status": "error", "error": str(e)}
                    writer.writerow(row)
                    f_out.flush()
                    _print_progress(processed, total, start_time)
                    try:
                        nxt = next(item_iter)
                        futures[executor.submit(_process_file_worker, nxt)] = nxt
                    except StopIteration:
                        pass

    print()  # newline after progress bar
    return pd.read_csv(out_csv, dtype={"utt_id": str})


# ─────────────────────────────────────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(merged: pd.DataFrame) -> dict:
    """
    Compute all evaluation metrics from the merged DataFrame
    (must contain both model predictions and so_* ground-truth columns).

    Returns a nested dict ready to be serialised to JSON.
    """
    report = {}

    ok = merged[merged["status"] == "ok"].copy()
    report["n_total"]    = len(merged)
    report["n_ok"]       = len(ok)
    report["n_errors"]   = int((merged["status"] == "error").sum())
    report["n_low_pron"] = int((merged["status"] == "low_pronunciation").sum())

    if len(ok) == 0:
        logging.warning("No successfully processed utterances – metrics skipped.")
        return report

    # ── 1. Pronunciation score (0-100) vs SpeechOcean total (0-100 scaled) ──
    pron   = ok["pronunciation_score"].dropna().astype(float)
    so_tot = (ok["so_total"].dropna().astype(float) * 10)   # scale to 0-100
    shared = ok.dropna(subset=["pronunciation_score", "so_total"])
    pron_s = shared["pronunciation_score"].astype(float)
    so_s   = shared["so_total"].astype(float) * 10

    pearson_r, pearson_p   = pearsonr(pron_s, so_s)
    spearman_r, spearman_p = spearmanr(pron_s, so_s)
    mae  = mean_absolute_error(so_s, pron_s)
    rmse = float(np.sqrt(np.mean((pron_s.values - so_s.values) ** 2)))

    report["pron_score_vs_so_total"] = {
        "n_samples":  len(shared),
        "pearson_r":  round(float(pearson_r), 4),
        "pearson_p":  round(float(pearson_p), 6),
        "spearman_r": round(float(spearman_r), 4),
        "spearman_p": round(float(spearman_p), 6),
        "mae":        round(float(mae), 4),
        "rmse":       round(float(rmse), 4),
        "pron_mean":  round(float(pron_s.mean()), 2),
        "pron_std":   round(float(pron_s.std()),  2),
        "so_mean":    round(float(so_s.mean()),   2),
        "so_std":     round(float(so_s.std()),    2),
    }

    # ── 2. Per-dimension correlations ────────────────────────────────────────
    dims = ["so_accuracy", "so_completeness", "so_fluency", "so_prosodic"]
    dim_corr = {}
    for dim in dims:
        if dim not in ok.columns:
            continue
        s = ok.dropna(subset=["pronunciation_score", dim])
        if len(s) < 5:
            continue
        p_r, p_p = pearsonr(s["pronunciation_score"].astype(float),
                             s[dim].astype(float) * 10)
        s_r, s_p = spearmanr(s["pronunciation_score"].astype(float),
                              s[dim].astype(float) * 10)
        dim_corr[dim] = {
            "n": len(s),
            "pearson_r":  round(float(p_r), 4),
            "spearman_r": round(float(s_r), 4),
        }
    report["pron_score_vs_so_dimensions"] = dim_corr

    # ── 3. CEFR classification metrics ───────────────────────────────────────
    # Ground-truth CEFR label derived from SpeechOcean total score
    shared2 = ok.dropna(subset=["so_total", "ensemble_prediction"])
    shared2 = shared2[shared2["ensemble_prediction"] != "N/A"].copy()
    shared2["so_cefr"] = shared2["so_total"].astype(float).apply(score_to_cefr)

    # Derive CEFR from Praat pronunciation score (scaled 0-100 -> 0-10)
    if "pronunciation_score" in shared2.columns:
        shared2["praat_cefr"] = (shared2["pronunciation_score"].astype(float) / 10.0).apply(score_to_cefr)
    else:
        shared2["praat_cefr"] = "N/A"

    # Map Praat 'q' (xxx) and 'xx' (xxban) to CEFR labels if available
    if "raw_xxx" in shared2.columns:
        shared2["raw_xxx"] = shared2["raw_xxx"].apply(map_q_to_cefr)
    if "raw_xxban" in shared2.columns:
        shared2["raw_xxban"] = shared2["raw_xxban"].apply(map_xx_to_cefr)

    cefr_metrics = {}
    model_cols = [("ensemble", "ensemble_prediction")] + \
                 [("Praat", "praat_cefr")] + \
                 [("Praat_xxx", "raw_xxx"), ("Praat_xxban", "raw_xxban")] + \
                 [(n, f"pred_{n}") for n, _ in MODELS]

    for model_name, col in model_cols:
        if col not in shared2.columns:
            continue
        
        # Filter out NaNs and "N/A" strings
        sub = shared2.dropna(subset=[col]).copy()
        sub = sub[sub[col] != "N/A"]
        
        sub[col] = sub[col].astype(str).str.lower()
        y_true = sub["so_cefr"].tolist()
        y_pred = sub[col].tolist()
        if not y_true:
            continue
        labels_present = sorted(set(y_true) | set(y_pred),
                                 key=lambda x: CEFR_ORDER.index(x) if x in CEFR_ORDER else 99)
        acc       = accuracy_score(y_true, y_pred)
        macro_f1  = f1_score(y_true, y_pred, average="macro",
                             labels=labels_present, zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted",
                               labels=labels_present, zero_division=0)
        cr = classification_report(y_true, y_pred, labels=labels_present,
                                   output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=labels_present).tolist()

        cefr_metrics[model_name] = {
            "n_samples":    len(sub),
            "accuracy":     round(float(acc), 4),
            "macro_f1":     round(float(macro_f1), 4),
            "weighted_f1":  round(float(weighted_f1), 4),
            "labels":       labels_present,
            "confusion_matrix": cm,
            "classification_report": {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in cr.items()
                if k not in ("macro avg", "weighted avg", "accuracy")
            },
        }
    report["cefr_classification"] = cefr_metrics

    # ── 4. Score distribution statistics ─────────────────────────────────────
    if "so_total" in ok.columns:
        report["so_score_distribution"] = {
            "mean":   round(float(ok["so_total"].mean()), 3),
            "median": round(float(ok["so_total"].median()), 3),
            "std":    round(float(ok["so_total"].std()), 3),
            "min":    float(ok["so_total"].min()),
            "max":    float(ok["so_total"].max()),
        }

    return report


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def _style_ax(ax, spine_clr="#444466"):
    ax.set_facecolor("#2a2a3e")
    for sp in ax.spines.values():
        sp.set_edgecolor(spine_clr)
    ax.tick_params(axis="both", colors="#aaaaaa", labelsize=8)


TITLE_KW = dict(color="white", fontsize=11, fontweight="bold", pad=8)
LABEL_KW = dict(color="#cccccc", fontsize=9)


def _cefr_color(label):
    lbl = str(label).lower()
    for k in sorted(CEFR_COLORS, key=len, reverse=True):
        if lbl.startswith(k):
            return CEFR_COLORS[k]
    return "#95a5a6"


def visualize_main(merged: pd.DataFrame, report: dict, out_path: str):
    """Main multi-panel evaluation figure."""
    ok = merged[merged["status"] == "ok"].copy()
    if len(ok) == 0:
        print("  No data for visualization – skipped.")
        return

    # Derive CEFR from so_total
    if "so_total" in ok.columns:
        ok["so_cefr"] = ok["so_total"].astype(float).apply(score_to_cefr)

    fig = plt.figure(figsize=(22, 30))
    fig.patch.set_facecolor("#1e1e2e")
    gs  = gridspec.GridSpec(5, 3, figure=fig, hspace=0.55, wspace=0.42)

    # ── 1. Scatter: pronunciation score vs SpeechOcean total ─────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    _style_ax(ax1)
    sub = ok.dropna(subset=["pronunciation_score", "so_total"])
    if len(sub):
        x_vals = sub["so_total"].astype(float) * 10
        y_vals = sub["pronunciation_score"].astype(float)
        ax1.scatter(x_vals, y_vals, alpha=0.35, s=18, color="#3498db",
                    edgecolors="none", label="utterance")
        # regression line
        m, b  = np.polyfit(x_vals, y_vals, 1)
        xs    = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax1.plot(xs, m * xs + b, color="#e74c3c", linewidth=1.8,
                 label=f"OLS  y={m:.2f}x+{b:.1f}")
        pr = report.get("pron_score_vs_so_total", {})
        ax1.set_title(
            f"Praat Pronunciation Score vs SpeechOcean Total\n"
            f"Pearson r={pr.get('pearson_r','?')}  "
            f"Spearman r={pr.get('spearman_r','?')}  "
            f"MAE={pr.get('mae','?')}  RMSE={pr.get('rmse','?')}",
            **TITLE_KW)
        ax1.legend(fontsize=8, facecolor="#2a222e", labelcolor="white",
                   edgecolor="#444466")
    ax1.set_xlabel("SpeechOcean Total Score (scaled 0-100)", **LABEL_KW)
    ax1.set_ylabel("Praat Pronunciation Score (0-100)", **LABEL_KW)

    # ── 2. SpeechOcean score distribution ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    _style_ax(ax2)
    if "so_total" in ok.columns:
        vals = ok["so_total"].dropna().astype(float)
        ax2.hist(vals, bins=range(0, 12), color="#9b59b6",
                 edgecolor="#1a252f", linewidth=0.7, alpha=0.9, align="left")
        ax2.axvline(vals.mean(), color="#e74c3c", linestyle="--", linewidth=1.5,
                    label=f"Mean {vals.mean():.1f}")
    ax2.set_title("SpeechOcean Total Score\nDistribution", **TITLE_KW)
    ax2.set_xlabel("Score (0-10)", **LABEL_KW)
    ax2.set_ylabel("Count", **LABEL_KW)
    ax2.legend(fontsize=7, facecolor="#2a222e", labelcolor="white", edgecolor="#444466")

    # ── 3. Per-dimension correlation bars ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3)
    dim_data = report.get("pron_score_vs_so_dimensions", {})
    if dim_data:
        labels = [d.replace("so_","") for d in dim_data]
        pearson_vals  = [dim_data[d]["pearson_r"]  for d in dim_data]
        spearman_vals = [dim_data[d]["spearman_r"] for d in dim_data]
        x = np.arange(len(labels))
        ax3.bar(x - 0.2, pearson_vals,  width=0.38, color="#3498db",
                label="Pearson r",  alpha=0.85, edgecolor="#222233")
        ax3.bar(x + 0.2, spearman_vals, width=0.38, color="#e74c3c",
                label="Spearman ρ", alpha=0.85, edgecolor="#222233")
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, fontsize=8, color="#aaaaaa")
        ax3.axhline(0, color="#aaaaaa", linewidth=0.7, linestyle="--")
        ax3.legend(fontsize=7, facecolor="#2a222e", labelcolor="white",
                   edgecolor="#444466")
    ax3.set_title("Correlation with\nSO Score Dimensions", **TITLE_KW)
    ax3.set_ylabel("Correlation", **LABEL_KW)
    ax3.set_ylim(-0.3, 1.0)

    # ── 4. CEFR model accuracy bar chart ─────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4)
    cefr_data = report.get("cefr_classification", {})
    if cefr_data:
        m_names  = list(cefr_data.keys())
        accs     = [cefr_data[m]["accuracy"]    for m in m_names]
        f1s      = [cefr_data[m]["macro_f1"]    for m in m_names]
        x_m      = np.arange(len(m_names))
        bars_acc = ax4.bar(x_m - 0.2, accs, width=0.38, color="#2ecc71",
                           label="Accuracy", alpha=0.85, edgecolor="#222233")
        bars_f1  = ax4.bar(x_m + 0.2, f1s,  width=0.38, color="#e67e22",
                           label="Macro-F1", alpha=0.85, edgecolor="#222233")
        for bar in bars_acc + bars_f1:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                     f"{h:.2f}", ha="center", va="bottom",
                     color="white", fontsize=7)
        ax4.set_xticks(x_m)
        ax4.set_xticklabels(m_names, rotation=25, ha="right",
                            fontsize=8, color="#aaaaaa")
        ax4.legend(fontsize=7, facecolor="#2a222e", labelcolor="white",
                   edgecolor="#444466")
    ax4.set_title("CEFR Classification Accuracy\nvs SpeechOcean Labels", **TITLE_KW)
    ax4.set_ylabel("Score", **LABEL_KW)
    ax4.set_ylim(0, 1.0)

    # ── 5. Numeric MAE per model ──────────────────────────────────────────────
    # ax5 = fig.add_subplot(gs[1, 2])
    # _style_ax(ax5)
    # if cefr_data:
    #     m_names2 = list(cefr_data.keys())
    #     maes     = [cefr_data[m]["numeric_mae"]  for m in m_names2]
    #     rmses    = [cefr_data[m]["numeric_rmse"] for m in m_names2]
    #     x_m2 = np.arange(len(m_names2))
    #     ax5.bar(x_m2 - 0.2, maes,  width=0.38, color="#1abc9c",
    #             label="MAE", alpha=0.85, edgecolor="#222233")
    #     ax5.bar(x_m2 + 0.2, rmses, width=0.38, color="#9b59b6",
    #             label="RMSE", alpha=0.85, edgecolor="#222233")
    #     ax5.set_xticks(x_m2)
    #     ax5.set_xticklabels(m_names2, rotation=25, ha="right",
    #                         fontsize=8, color="#aaaaaa")
    #     ax5.legend(fontsize=7, facecolor="#2a222e", labelcolor="white",
    #                edgecolor="#444466")
    # ax5.set_title("Numeric Error (CEFR→score)\nvs SpeechOcean Total", **TITLE_KW)

    # ── 6. Scatter: ensemble numeric vs SpeechOcean total ────────────────────
    # ax6 = fig.add_subplot(gs[2, :2])
    # _style_ax(ax6)
    # if "ensemble_prediction" in ok.columns and "so_total" in ok.columns:
    #     sub2 = ok.dropna(subset=["ensemble_prediction", "so_total"])
    #     sub2 = sub2[sub2["ensemble_prediction"] != "N/A"].copy()
    #     sub2["pred_num"] = sub2["ensemble_prediction"].str.lower().map(CEFR_TO_SCORE).fillna(5.0)
    #     if len(sub2):
    #         jitter_x = np.random.RandomState(42).uniform(-0.2, 0.2, len(sub2))
    #         jitter_y = np.random.RandomState(42).uniform(-0.1, 0.1, len(sub2))
    #         colors = sub2["ensemble_prediction"].str.lower().map(_cefr_color)
    #         ax6.scatter(sub2["so_total"].astype(float) + jitter_x,
    #                     sub2["pred_num"] + jitter_y,
    #                     c=colors, alpha=0.5, s=20, edgecolors="none")
    #         ax6.set_xticks(range(0, 11))
    #         ax6.set_yticks(sorted(CEFR_TO_SCORE.values()))
    #         ax6.set_yticklabels(
    #             [f"{v} ({k})" for k, v in sorted(CEFR_TO_SCORE.items(),
    #                                                key=lambda x: x[1])],
    #             fontsize=8, color="#aaaaaa")
    # ax6.set_title("Ensemble CEFR Prediction (numeric midpoint)\nvs SpeechOcean Total Score",
    #               **TITLE_KW)
    # ax6.set_xlabel("SpeechOcean Total Score (0-10)", **LABEL_KW)
    # ax6.set_ylabel("CEFR Midpoint Score", **LABEL_KW)

    # ── 7. CEFR predicted vs. ground-truth distribution (stacked bar) ────────
    ax7 = fig.add_subplot(gs[2, 2])
    _style_ax(ax7)
    if "so_cefr" in ok.columns and "ensemble_prediction" in ok.columns:
        sub3 = ok[ok["ensemble_prediction"] != "N/A"].dropna(
            subset=["so_cefr", "ensemble_prediction"])
        labels_present = [l for l in CEFR_ORDER
                          if l in sub3["so_cefr"].values or
                          l in sub3["ensemble_prediction"].str.lower().values]
        gt_counts   = sub3["so_cefr"].value_counts()
        pred_counts = sub3["ensemble_prediction"].str.lower().value_counts()
        x_c = np.arange(len(labels_present))
        ax7.bar(x_c - 0.2, [gt_counts.get(l, 0) for l in labels_present],
                width=0.38, color="#3498db", label="Ground-truth (SO)",
                alpha=0.85, edgecolor="#222233")
        ax7.bar(x_c + 0.2, [pred_counts.get(l, 0) for l in labels_present],
                width=0.38, color="#e74c3c", label="Ensemble pred",
                alpha=0.85, edgecolor="#222233")
        ax7.set_xticks(x_c)
        ax7.set_xticklabels([l.upper() for l in labels_present],
                            fontsize=8, color="#aaaaaa")
        ax7.legend(fontsize=7, facecolor="#2a222e", labelcolor="white",
                   edgecolor="#444466")
    ax7.set_title("CEFR Label Distribution:\nGround-truth vs Predicted", **TITLE_KW)
    ax7.set_ylabel("Count", **LABEL_KW)

    # ── 8. Pronunciation score box-plot per SpeechOcean score band ───────────
    ax8 = fig.add_subplot(gs[3, :2])
    _style_ax(ax8)
    if "pronunciation_score" in ok.columns and "so_total" in ok.columns:
        sub4 = ok.dropna(subset=["pronunciation_score", "so_total"])
        groups  = sorted(sub4["so_total"].astype(int).unique())
        box_data  = [sub4[sub4["so_total"].astype(int) == g]["pronunciation_score"]
                     .astype(float).dropna().values for g in groups]
        box_data  = [d for d in box_data if len(d) > 0]
        valid_grp = [g for g, d in zip(groups, [sub4[sub4["so_total"].astype(int) == g]["pronunciation_score"]
                                                 .astype(float).dropna().values
                                                 for g in groups]) if len(d) > 0]
        if box_data:
            bp = ax8.boxplot(box_data, patch_artist=True, notch=False,
                             medianprops=dict(color="#e74c3c", linewidth=1.5))
            palette = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(box_data)))
            for patch, clr in zip(bp["boxes"], palette):
                patch.set_facecolor(clr)
                patch.set_alpha(0.80)
            for el in ["whiskers", "caps", "fliers"]:
                for item in bp[el]:
                    item.set_color("#aaaaaa")
            ax8.set_xticklabels([str(g) for g in valid_grp],
                                fontsize=8, color="#aaaaaa")
    ax8.set_title("Praat Pronunciation Score\nper SpeechOcean Total Score Band", **TITLE_KW)
    ax8.set_xlabel("SpeechOcean Total Score (0-10)", **LABEL_KW)
    ax8.set_ylabel("Praat Pronunciation Score (0-100)", **LABEL_KW)

    # ── 9. Summary text panel ─────────────────────────────────────────────────
    ax9 = fig.add_subplot(gs[3, 2])
    ax9.set_facecolor("#2a2a3e")
    ax9.axis("off")
    pr   = report.get("pron_score_vs_so_total", {})
    ens  = report.get("cefr_classification", {}).get("ensemble", {})
    lines = [
        ("SPEECHOCEAN762 EVAL", "#ffffff", 10, "bold"),
        ("", None, 4, "normal"),
        (f"Split        : {SPLIT}", "#cccccc", 8, "normal"),
        (f"Total utts   : {report.get('n_total', '?')}", "#cccccc", 8, "normal"),
        (f"Processed    : {report.get('n_ok', '?')}", "#2ecc71", 8, "normal"),
        (f"Errors       : {report.get('n_errors', '?')}", "#e74c3c", 8, "normal"),
        ("", None, 4, "normal"),
        ("Pron score vs SO total:", "#aaaaaa", 8, "normal"),
        (f"  Pearson r  : {pr.get('pearson_r', '?')}", "#cccccc", 8, "normal"),
        (f"  Spearman ρ : {pr.get('spearman_r', '?')}", "#cccccc", 8, "normal"),
        (f"  MAE        : {pr.get('mae', '?')}", "#cccccc", 8, "normal"),
        (f"  RMSE       : {pr.get('rmse', '?')}", "#cccccc", 8, "normal"),
        ("", None, 4, "normal"),
        ("Ensemble CEFR classification:", "#aaaaaa", 8, "normal"),
        (f"  Accuracy   : {ens.get('accuracy', '?')}", "#cccccc", 8, "normal"),
        (f"  Macro-F1   : {ens.get('macro_f1', '?')}", "#cccccc", 8, "normal"),
    ]
    y = 0.98
    for text, clr, fs, fw in lines:
        if clr is None:
            y -= 0.025
            continue
        ax9.text(0.05, y, text, transform=ax9.transAxes,
                 color=clr, fontsize=fs, fontweight=fw, va="top")
        y -= 0.065 if fs >= 8 else 0.03

    # ── 10. Per-speaker-gender analysis (if metadata available) ──────────────
    ax10 = fig.add_subplot(gs[4, :])
    _style_ax(ax10)
    if "gender" in merged.columns and "pronunciation_score" in ok.columns:
        m_ok = ok[ok["gender"].notna() & (ok["gender"] != "unknown")]
        if len(m_ok) > 0:
            genders = m_ok["gender"].unique()
            g_data  = [m_ok[m_ok["gender"] == g]["pronunciation_score"]
                       .dropna().astype(float).values for g in genders]
            g_data  = [(g, d) for g, d in zip(genders, g_data) if len(d) > 0]
            if g_data:
                for i, (g, d) in enumerate(g_data):
                    ax10.violinplot([d], positions=[i], showmedians=True)
                ax10.set_xticks(range(len(g_data)))
                ax10.set_xticklabels([g.upper() for g, _ in g_data],
                                     fontsize=9, color="#aaaaaa")
                ax10.set_title("Pronunciation Score by Speaker Gender", **TITLE_KW)
                ax10.set_ylabel("Pronunciation Score (0-100)", **LABEL_KW)
    else:
        ax10.axis("off")
        ax10.text(0.5, 0.5, "Gender metadata not available",
                  ha="center", va="center", transform=ax10.transAxes,
                  color="#aaaaaa", fontsize=10)

    fig.suptitle(f"SpeechOcean762 Evaluation  –  {SPLIT.title()} split",
                 color="white", fontsize=14, fontweight="bold", y=0.998)
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Main evaluation figure saved to: {out_path}")


def visualize_confusion_matrices(report: dict, merged: pd.DataFrame, out_path: str):
    """One confusion-matrix subplot per model."""
    ok = merged[merged["status"] == "ok"].copy()
    if len(ok) == 0:
        return

    if "so_total" in ok.columns:
        ok["so_cefr"] = ok["so_total"].astype(float).apply(score_to_cefr)

    cefr_data  = report.get("cefr_classification", {})
    model_cols = [("ensemble", "ensemble_prediction")] + \
                 [("Praat", "praat_cefr")] + \
                 [("Praat_xxx", "raw_xxx"), ("Praat_xxban", "raw_xxban")] + \
                 [(n, f"pred_{n}") for n, _ in MODELS]
    valid_mods = [(nm, col) for nm, col in model_cols
                  if col in ok.columns and nm in cefr_data]

    if not valid_mods:
        return

    n_cols = 3
    n_rows = (len(valid_mods) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6 * n_cols, 5 * n_rows))
    fig.patch.set_facecolor("#1e1e2e")
    axes = np.array(axes).flatten()

    for idx, (model_name, col) in enumerate(valid_mods):
        ax  = axes[idx]
        ax.set_facecolor("#2a2e3e")
        for sp in ax.spines.values():
            sp.set_edgecolor("#444466")

        labels = cefr_data[model_name].get("labels", CEFR_ORDER)
        cm     = np.array(cefr_data[model_name].get("confusion_matrix", []))
        if cm.size == 0:
            ax.axis("off")
            continue

        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([l.upper() for l in labels],
                           fontsize=9, color="#cccccc")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([l.upper() for l in labels],
                           fontsize=9, color="#cccccc")
        ax.set_xlabel("Predicted", color="#cccccc", fontsize=9)
        ax.set_ylabel("True (SO)", color="#cccccc", fontsize=9)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thresh else "#333344")

        acc = cefr_data[model_name].get("accuracy", 0.0)
        f1  = cefr_data[model_name].get("macro_f1", 0.0)
        ax.set_title(f"{model_name.upper()}\nAcc={acc:.3f}  F1={f1:.3f}",
                     color="white", fontsize=10, fontweight="bold", pad=6)
        fig.colorbar(im, ax=ax)

    # Hide unused axes
    for ax in axes[len(valid_mods):]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices  –  Predicted CEFR vs SpeechOcean-derived CEFR",
                 color="white", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    logging.info(f"  Confusion matrices saved to   : {out_path}")


def visualize_feature_distributions(merged: pd.DataFrame, out_path: str):
    """Visualize distributions of extract features used in ML."""
    ok = merged[merged["status"] == "ok"].copy()
    if len(ok) == 0:
        return

    # Identify feature columns (prefixed with raw_ in the dataframe)
    feats = [f for f in FEATURES_FOR_ML if f"raw_{f}" in ok.columns]
    
    if not feats:
        return

    n_cols = 4
    n_rows = (len(feats) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    fig.patch.set_facecolor("#1e1e2e")
    axes = np.array(axes).flatten()
    
    for idx, feat in enumerate(feats):
        ax = axes[idx]
        col = f"raw_{feat}"
        # Filter numeric only
        vals = pd.to_numeric(ok[col], errors='coerce').dropna()
        
        ax.set_facecolor("#2a2e3e")
        for sp in ax.spines.values():
            sp.set_edgecolor("#444466")
        ax.tick_params(axis="both", colors="#aaaaaa", labelsize=8)
        
        if len(vals) > 0:
            ax.hist(vals, bins=30, color="#3498db", alpha=0.8, edgecolor="#222233")
            mean_val = vals.mean()
            ax.axvline(mean_val, color="#e74c3c", linestyle="--", linewidth=1, 
                       label=f"Mean: {mean_val:.2f}")
            ax.legend(fontsize=7, facecolor="#2a222e", labelcolor="white", edgecolor="#444466")
            
        ax.set_title(feat, color="white", fontsize=10, fontweight="bold")
        
    for ax in axes[len(feats):]:
        ax.axis("off")
        
    fig.suptitle("Feature Distributions (ML features)", color="white", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logging.info(f"  Feature distribution plots saved to: {out_path}")


def print_summary(report: dict):
    """Print a human-readable evaluation summary to stdout."""
    SEP = "=" * 70
    logging.info(f"\n{SEP}")
    logging.info("  SPEECHOCEAN762 EVALUATION SUMMARY")
    logging.info(SEP)
    logging.info(f"  Split            : {SPLIT}")
    logging.info(f"  Total utterances : {report.get('n_total', '?')}")
    logging.info(f"  Processed OK     : {report.get('n_ok', '?')}")
    logging.info(f"  Errors           : {report.get('n_errors', '?')}")

    pr = report.get("pron_score_vs_so_total", {})
    if pr:
        logging.info(f"\n  ── Praat Pronunciation Score vs SpeechOcean Total (scaled 0-100) ──")
        logging.info(f"  Samples    : {pr.get('n_samples')}")
        logging.info(f"  Pearson r  : {pr.get('pearson_r')}  (p={pr.get('pearson_p')})")
        logging.info(f"  Spearman ρ : {pr.get('spearman_r')}  (p={pr.get('spearman_p')})")
        logging.info(f"  MAE        : {pr.get('mae')}")
        logging.info(f"  RMSE       : {pr.get('rmse')}")
        logging.info(f"  Pron mean  : {pr.get('pron_mean')} ± {pr.get('pron_std')}")
        logging.info(f"  SO mean    : {pr.get('so_mean')} ± {pr.get('so_std')}")

    dim = report.get("pron_score_vs_so_dimensions", {})
    if dim:
        logging.info(f"\n  ── Per-dimension correlations ──")
        logging.info(f"  {'Dimension':<20}  {'Pearson r':>10}  {'Spearman ρ':>10}  {'n':>6}")
        logging.info(f"  {'-'*20}  {'-'*10}  {'-'*10}  {'-'*6}")
        for d, v in dim.items():
            logging.info(f"  {d.replace('so_',''):<20}  {v['pearson_r']:>10.4f}  "
                  f"{v['spearman_r']:>10.4f}  {v['n']:>6}")

    cefr = report.get("cefr_classification", {})
    if cefr:
        logging.info(f"\n  ── CEFR Classification (vs SpeechOcean-derived labels) ──")
        hdr = f"  {'Model':<12}  {'Accuracy':>8}  {'Macro-F1':>8}  {'N':>6}"
        logging.info(hdr)
        logging.info(f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*6}")
        for m, v in cefr.items():
            logging.info(f"  {m:<12}  {v['accuracy']:>8.4f}  {v['macro_f1']:>8.4f}  {v['n_samples']:>6}")

        # Add per-class F1 for ensemble
        if "ensemble" in cefr and "per_class_f1" in cefr["ensemble"]:
            logging.info(f"\n  ── Per-Class F1 for Ensemble ──")
            pc_f1 = cefr["ensemble"]["per_class_f1"]
            for cls, f1 in sorted(pc_f1.items()):
                logging.info(f"    {cls.upper()}: {f1:.4f}")

    logging.info(SEP)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logging.info("=" * 70)
    logging.info("  SPEECHOCEAN762 EVALUATION")
    logging.info("=" * 70)
    logging.info(f"  Loading data from : {SPEECHOCEAN_DIR}")
    logging.info(f"  Split             : {SPLIT}")

    # ── 1. Load ground-truth scores ──────────────────────────────────────────
    logging.info("\n  Loading scores.json ...")
    scores = load_scores(SPEECHOCEAN_DIR)
    logging.info(f"  Found {len(scores)} scored utterances.")

    # ── 2. Load wav.scp ──────────────────────────────────────────────────────
    logging.info(f"  Loading wav.scp ({SPLIT}) ...")
    utt2wav = load_wav_scp(SPEECHOCEAN_DIR, SPLIT)
    # Keep only utterances that have both audio and ground-truth
    utt2wav = {uid: p for uid, p in utt2wav.items() if uid in scores}
    logging.info(f"  Utterances with audio + scores: {len(utt2wav)}")

    if MAX_UTTERANCES is not None:
        utt2wav = dict(list(utt2wav.items())[:MAX_UTTERANCES])
        logging.info(f"  (capped at {MAX_UTTERANCES} for quick testing)")

    # ── 3. Load speaker metadata ─────────────────────────────────────────────
    logging.info("  Loading speaker metadata ...")
    spk_meta = load_speaker_meta(SPEECHOCEAN_DIR, SPLIT)

    # ── 4. Run assessment pipeline ───────────────────────────────────────────
    out_csv = os.path.join(OUTPUT_DIR, "speechocean_eval_results.csv")
    logging.info(f"\n  Starting assessment → {out_csv}")
    results_df = run_assessment(utt2wav, out_csv)

    # ── 5. Merge with ground truth and speaker metadata ──────────────────────
    logging.info("  Merging with ground-truth scores ...")
    # Coerce utt_id to str everywhere – pandas may infer the CSV column as
    # int64 when all values are purely numeric (e.g. "000030012" → 30012).
    results_df["utt_id"] = results_df["utt_id"].astype(str)

    scores_df = pd.DataFrame.from_dict(scores, orient="index").reset_index()
    scores_df.rename(columns={"index": "utt_id"}, inplace=True)
    scores_df["utt_id"] = scores_df["utt_id"].astype(str)

    merged = results_df.merge(scores_df, on="utt_id", how="left")

    if len(spk_meta) > 0 and "utt_id" in spk_meta.columns:
        spk_meta["utt_id"] = spk_meta["utt_id"].astype(str)
        merged = merged.merge(spk_meta, on="utt_id", how="left")

    # ── 5b. Print Label Distribution ─────────────────────────────────────────
    if "so_total" in merged.columns:
        valid_rows = merged.dropna(subset=["so_total"])
        if len(valid_rows) > 0:
            logging.info("\n  ── Ground-Truth Label Distribution (Evaluation Split) ──")
            vals = valid_rows["so_total"].astype(float)
            labels = vals.apply(score_to_cefr)
            counts = labels.value_counts()
            
            total_count = len(labels)
            for label in CEFR_ORDER:
                c = counts.get(label, 0)
                logging.info(f"    {label.upper():<2}: {c:>5} ({c/total_count*100:>5.1f}%)")
            logging.info(f"    TOTAL: {total_count}")
        else:
            logging.warning("  No ground-truth scores found in merged data.")

    # Save merged CSV
    merged_csv = os.path.join(OUTPUT_DIR, "speechocean_eval_merged.csv")
    merged.to_csv(merged_csv, index=False)
    logging.info(f"  Merged results saved to       : {merged_csv}")

    # ── 6. Compute metrics ───────────────────────────────────────────────────
    logging.info("  Computing evaluation metrics ...")
    report = compute_metrics(merged)

    # Save JSON report
    report_path = os.path.join(OUTPUT_DIR, "speechocean_eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logging.info(f"  Evaluation report saved to    : {report_path}")

    # ── 7. Print summary ─────────────────────────────────────────────────────
    print_summary(report)

    # ── 8. Visualizations ────────────────────────────────────────────────────
    logging.info("\n  Generating visualizations ...")
    try:
        visualize_main(merged, report,
                       os.path.join(OUTPUT_DIR, "speechocean_eval_plots.png"))
    except Exception as e:
        logging.warning(f"  main plot failed – {e}")

    try:
        visualize_confusion_matrices(
            report, merged,
            os.path.join(OUTPUT_DIR, "speechocean_confusion.png"))
    except Exception as e:
        logging.warning(f"  confusion matrix plot failed – {e}")

    try:
        visualize_feature_distributions(
            merged,
            os.path.join(OUTPUT_DIR, "speechocean_feature_dist.png"))
    except Exception as e:
        logging.warning(f"  feature distribution plot failed – {e}")

    logging.info("\n" + "=" * 70)
    logging.info("  EVALUATION COMPLETE")
    logging.info(f"  Results in: {OUTPUT_DIR}")
    logging.info("=" * 70)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()

