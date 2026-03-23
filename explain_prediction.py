#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Run a single file through the SpeechOcean762 model pipeline
and generate SHAP explanations for its prediction.

Usage:
    python -m Speechat.explain_prediction --file path/to/audio.wav --model_dir path/to/models
"""

import os
import sys
import pickle
import argparse
import numpy as np
import warnings
from typing import Dict, Tuple
from collections import defaultdict

# Suppress warnings
warnings.filterwarnings("ignore")

try:
    import shap
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use("Agg")  # Use non-interactive backend
except ImportError as e:
    print(f"Error: {e}")
    print("Please install required libraries: pip install shap matplotlib")
    sys.exit(1)

from parselmouth.praat import run_file
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Assumes structure: Speechat/explain_prediction.py
# If ran from root as python -m Speechat.explain_prediction
ROOT_DIR   = os.path.dirname(SCRIPT_DIR) # e.g. D:\work\IDE\PyCharm\test_myprosody

# Paths
DEFAULT_MODEL_DIR = os.path.join(ROOT_DIR, "Speechat", "essen_TD_MY_NandNoN_mod")
PRAAT_SCRIPT_PATH = os.path.join(ROOT_DIR, "Speechat", "dataset", "essen", "MLTRNL.praat")
TEMP_DIR          = os.path.join(ROOT_DIR, "temp_praat")

# Feature definition (Must match speechocean_eval.py / train_speechocean.py logic)
FEATURE_NAMES_27 = [
    "avepauseduratin", "avelongpause", "speakingtot", "avenumberofwords",
    "articulationrate", "inpro", "f1norm", "mr", "q25", "q50", "q75", "std",
    "fmax", "fmin", "vowelinx1", "vowelinx2", "formantmean", "formantstd",
    "nuofwrds", "npause", "ins", "fillerratio", "xx", "xxx", "totsco",
    "xxban", "speakingrate",
]

# The subset used for ML (14 features + label/xxx removed later)
# From speechocean_eval.py reducation logic
FEATURES_FOR_ML = [
    "avepauseduratin", "avelongpause", "speakingtot", "articulationrate", "mr",
    "q50", "std", "fmax", "fmin", "vowelinx2", "formantmean", "formantstd", "ins"
]

# CEFR Classes (for decoding predictions)
CEFR_CLASSES = ["a", "a1", "a2", "b1", "b2", "c"]

# Feature Interpretation Metadata
# Heuristics for English learners (approximate thresholds)
FEATURE_METADATA = {
    # ── Speed & Fluency ──
    "articulationrate": {
        "name": "Speech Speed",
        "unit": "syll./sec",
        "description": "Speed of talking (excluding pauses).",
        "evaluator": lambda x: "Too Slow (Try to speak faster)" if x < 3.0 else ("Fast (Good fluency)" if x > 5.2 else "Normal Speed"),
        "reasoning": lambda x, shap_v: (
            "Fast speech is a strong indicator of higher proficiency (B2+)." if x > 5.2 else
            ("Slow speech often indicates hesitation or vocabulary searching (A1/A2)." if x < 3.0 else
             "Moderate speed is typical of intermediate (B1) speakers.")
        )
    },
    "speakingtot": {
        "name": "Total Duration",
        "unit": "seconds",
        "description": "Total time of speech (including silence).",
        "evaluator": lambda x: "Very Brief" if x < 3 else "Normal Length",
        "reasoning": lambda x, shap_v: (
            "Extremely short responses provide insufficient data for high proficiency assessment." if x < 3 else
            "Standard response length allows for better assessment of structure and vocabulary."
        )
    },
    
    # ── Pausing ──
    "avepauseduratin": {
        "name": "Avg Pause Length",
        "unit": "seconds",
        "description": "Average length of logic breaks/pauses.",
        "evaluator": lambda x: "Long pauses (Sound hesitant)" if x > 0.7 else ("Smooth flow (Short pauses)" if x < 0.4 else "Normal Pausing"),
        "reasoning": lambda x, shap_v: (
            "Frequent long pauses disrupt fluency, signaling difficulty in formulation." if x > 0.7 else
            ("Short, natural pauses indicate confident sentence planning." if x < 0.4 else
             "Average pause length suggests standard processing time.")
        )
    },
    "avelongpause": {
        "name": "Long Pauses",
        "unit": "count",
        "description": "Number of unnaturally long silent breaks.",
        "evaluator": lambda x: "Frequent interruptions" if x > 2 else "Few/No interruptions",
        "reasoning": lambda x, shap_v: (
             "Multiple long silences break the rhythm and indicate struggles with fluency." if x > 2 else
             "Minimal interruptions contribute to a natural, fluent speaking style."
        )
    },

    # ── Intonation / Pitch ──
    "std": {
        "name": "Intonation Variety",
        "unit": "Hz",
        "description": "How much your pitch varies (expressiveness).",
        "evaluator": lambda x: "Monotonous (Try more expression)" if x < 25 else "Expressive Tone",
        "reasoning": lambda x, shap_v: (
            "Flat intonation (monotone) is often perceived as less engaging or 'reading-like'." if x < 25 else
            "Varied pitch suggests natural, expressive communication linked to higher proficiency."
        )
    },
    "fmax": {
        "name": "Highest Pitch",
        "unit": "Hz",
        "description": "The highest tone reached.",
        "evaluator": lambda x: f"Peak: {x:.0f} Hz",
        "reasoning": lambda x, shap_v: "Pitch range features contribute to speaker profiling."
    },
    "fmin": {
        "name": "Lowest Pitch",
        "unit": "Hz",
        "description": "The lowest tone reached (baseline).",
        "evaluator": lambda x: f"Base: {x:.0f} Hz",
        "reasoning": lambda x, shap_v: "Pitch baseline contributes to intonation analysis."
    },
    "q50": {
        "name": "Average Pitch",
        "unit": "Hz",
        "description": "Median pitch level.",
        "evaluator": lambda x: f"Avg: {x:.0f} Hz",
        "reasoning": lambda x, shap_v: "Median pitch helps normalize intonation features."
    },

    # ── Pronunciation / Acoustic Quality ──
    "formantmean": {
        "name": "Vowel Clarity",
        "unit": "Hz",
        "description": "Average resonance (clarity of vowel sounds).", 
        "evaluator": lambda x: "", # Context dependent
        "reasoning": lambda x, shap_v: "Clear formant structures are associated with distinct vowel pronunciation."
    },
    "formantstd": {
        "name": "Vowel Consist.",
        "unit": "Hz",
        "description": "Consistency of vowel pronunciation.",
        "evaluator": lambda x: "",
        "reasoning": lambda x, shap_v: "Consistent formant patterns suggest stable pronunciation habits."
    },
    "vowelinx2": {
        "name": "Vowel Index",
        "unit": "",
        "description": "Metric of central vs clear vowels.",
        "evaluator": lambda x: "",
        "reasoning": lambda x, shap_v: "Measures the distinctness of vowel space utilization."
    },
    "mr": {
        "name": "Rhythm Metric",
        "unit": "",
        "description": "Measure of speech rhythm stability.",
        "evaluator": lambda x: "",
        "reasoning": lambda x, shap_v: "Rhythmic stability is key for intelligibility."
    },
    "ins": {
        "name": "Articulation Qual.",
        "unit": "",
        "description": "Metric of sound unit formation.",
        "evaluator": lambda x: "",
        "reasoning": lambda x, shap_v: "Captures the precision of articulation events."
    }
}

MODELS_TO_LOAD = [
    ("CART", "CART_model.sav"),
    ("KNN",  "KNN_model.sav"),
    ("LDA",  "LDA_model.sav"),
    ("LR",   "LR_model.sav"),
    ("NB",   "NB_model.sav"),
    ("SVM",  "SVN_model.sav"),
    ("RF",   "RF_model.sav"),
    ("GB",   "GB_model.sav"),
    ("ETC",  "ETC_model.sav"),
    ("STACK", "STACK_model.sav"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(audio_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Run Praat script and normalize features exactly as in training/evaluation.
    Returns:
        X (np.ndarray): Shape (1, 13) preprocessed feature vector
        raw_dict (dict): Raw feature values for debugging
    """
    if not os.path.exists(PRAAT_SCRIPT_PATH):
        raise FileNotFoundError(f"Praat script not found at: {PRAAT_SCRIPT_PATH}")

    # Ensure temp dir exists for Praat TextGrid output
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    try:
        # Arguments: silence_thresh, dip_thresh, min_pause, keep_files, sound_in, dir_out, ...
        objects = run_file(
            PRAAT_SCRIPT_PATH, 
            -20, 2, 0.3, "yes", 
            audio_path, 
            TEMP_DIR, 
            80, 400, 0.01,
            capture_output=True
        )
        # Parse output string (27 values space-separated)
        z1 = str(objects[1]).strip().split()
    except Exception as e:
        raise RuntimeError(f"Praat extraction failed: {e}")

    # Map to names
    raw_dict = {}
    for i, name in enumerate(FEATURE_NAMES_27):
        val = z1[i] if i < len(z1) else "?"
        try:
            raw_dict[name] = float(val) if val != "?" else float("nan")
        except ValueError:
            raw_dict[name] = float("nan")

    # Select specific features for ML (13 cols)
    # Be careful to match the order: train_speechocean.py > prepare_dataset
    # Logic:
    # 1. Select columns
    # 2. Convert raw values to float
    # 3. Handle <= 0 values (replace with 1e-10)
    # 4. Log transform
    # 5. Handle Inf/NaN
    
    # Extract values in correct order
    row_values = [raw_dict.get(n, float("nan")) for n in FEATURES_FOR_ML]
    X = np.array([row_values], dtype=float)
    
    # Preprocessing
    # Handle zeros: 
    # avepauseduratin=0 is physically possible (no pauses), but log(0) is -inf.
    # Using 1e-10 creates a value of -23, which is a massive outlier compared to normal values (~ -1).
    # We use 1e-3 (1ms) as a floor, resulting in log(1e-3) = -6.9.
    # This preserves the "smallest value" signal without breaking linear models.
    X = np.where(X <= 0, 1e-3, X)
    X = np.log(X)
    X = np.nan_to_num(X, nan=0.0, posinf=1e3, neginf=-1e3);
    
    return X, raw_dict

# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_models(model_dir: str):
    loaded_models = []
    print(f"Loading models from: {model_dir}")
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory not found: {model_dir}")
        return []

    for name, filename in MODELS_TO_LOAD:
        path = os.path.join(model_dir, filename)
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    model = pickle.load(f)
                loaded_models.append((name, model))
            except Exception as e:
                print(f"  Failed to load {name}: {e}")
        else:
            print(f"  Model file missing: {filename}")
            
    return loaded_models

# ─────────────────────────────────────────────────────────────────────────────
# SHAP Explanation
# ─────────────────────────────────────────────────────────────────────────────

def explain_model(name, model, X_preprocessed, feature_names, output_dir, raw_feature_values=None):
    """
    Generate SHAP explanation for a single model.
    Handles Tree-based vs Kernel-based differences.
    """
    print(f"\nExplaining {name}...")
    
    # Check if model is a Pipeline
    estimator = model
    step_name = 'clf' # default for simple pipeline
    
    # If it's a pipeline, we need to extract the classifier 
    # and handle the scaling step if it exists.
    # Note: X_preprocessed is already log-transformed but NOT StandardScaled (unless we do it here).
    # The models in train_speechocean.py are Pipelines: StandardScaler -> Classifier
    
    if isinstance(model, Pipeline):
        # We need to apply the scaler transform manually to X before passing to SHAP
        # because SHAP expects the input to the final estimator.
        try:
            # Assume steps are [('scaler', ...), ('clf', ...)]
            scaler = model.named_steps['scaler']
            estimator = model.named_steps['clf']
            
            # Transform input
            X_scaled = scaler.transform(X_preprocessed)
        except Exception as e:
            print(f"  Could not extract scaler/clf from pipeline: {e}")
            return
    else:
        # If not a pipeline (legacy models), assume X_preprocessed corresponds to input
        # (check if global scaling is needed - skipped here for simplicity, assuming new pipeline format)
        X_scaled = X_preprocessed
        estimator = model

    # Determine Explainer type
    # TreeExplainer is best for: RandomForest, GradientBoosting, ExtraTrees, DecisionTree
    tree_models = (
        "RandomForestClassifier", "GradientBoostingClassifier", 
        "ExtraTreesClassifier", "DecisionTreeClassifier", 
        "HistGradientBoostingClassifier"
    )
    estimator_name = estimator.__class__.__name__
    
    explainer = None
    try:
        if estimator_name in tree_models:
            # TreeExplainer
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(X_scaled)
        elif estimator_name in ("LogisticRegression", "LinearDiscriminantAnalysis", "RidgeClassifier"):
             # LinearExplainer (Linear models)
             background = np.zeros_like(X_scaled) 
             explainer = shap.LinearExplainer(estimator, background)
             shap_values = explainer.shap_values(X_scaled)
        else:
             # Fallback: KernelExplainer for KNN, SVM, NB, Stacking, etc.
             print(f"  Using KernelExplainer for {estimator_name} (this may be slow)...")
             
             # Use a simple background (zeros = mean since we use PowerTransformer/StandardScaler)
             background = np.zeros_like(X_scaled)
             
             # Prefer predict_proba for classifiers to get continuous explanations
             if hasattr(estimator, "predict_proba"):
                 predict_fn = estimator.predict_proba
             else:
                 predict_fn = estimator.predict
                 
             explainer = shap.KernelExplainer(predict_fn, background)
             
             # Calculate shap values (nsamples controls speed/accuracy)
             with warnings.catch_warnings():
                 warnings.simplefilter("ignore")
                 shap_values = explainer.shap_values(X_scaled, nsamples=100)

    except Exception as e:
        print(f"  SHAP failed for {name}: {e}")
        return

    # Check prediction to focus explanation on the predicted class
    prediction_idx = estimator.predict(X_scaled)[0]
    # Prediction might be a string (label) or int index depending on how it was trained.
    # In train_speechocean, 'cefr' labels are strings. Sklearn usually encodes them.
    # We need to find the index of the predicted class in model.classes_
    
    predicted_label = prediction_idx # This is the label (e.g., 'a1')
    predicted_class_idx = -1
    
    if hasattr(estimator, "classes_"):
        classes = estimator.classes_
        # Find index
        for idx, cls in enumerate(classes):
            if cls == predicted_label:
                predicted_class_idx = idx
                break
    
    if predicted_class_idx == -1:
        print(f"  Could not map prediction {predicted_label} to class index.")
        return

    print(f"  Prediction: {predicted_label}")
    
    # Select SHAP values for the predicted class
    # shap_values is distinct for different explainers.
    # TreeExplainer for multiclass returns a list of arrays (one per class).
    # LinearExplainer might return array.
    
    vals_to_plot = None
    
    if isinstance(shap_values, list):
        # Multiclass: [ (n_samples, n_features), ... ]
        vals_to_plot = shap_values[predicted_class_idx]
    elif hasattr(shap_values, 'values') and len(shap_values.shape) == 3: # Check for shap.Explanation object or array
         # (n_samples, n_features, n_classes) - sometimes returned by updated SHAP
         vals_to_plot = shap_values[:, :, predicted_class_idx]
    elif not isinstance(shap_values, list) and len(shap_values.shape) == 3:
         # Numpy array (n_samples, n_features, n_classes)
         vals_to_plot = shap_values[:, :, predicted_class_idx]
    else:
        # Binary or single output
        vals_to_plot = shap_values

    # Force plot (interactive JS) is hard to save to static file without HTML.
    # We will use summary_plot (bar) or waterfall if available (for single instance).
    
    # NEW: Create a clean figure and axis for saving
    plt.figure()
    
    try:
        # Create a simple representation for the plot
        # shap.plots.waterfall(shap_values[predicted_class_idx][0]) # requires Explanation object
        
        # Fallback to summary_plot (bar) for local explanation
        # For a single instance, pass it as matrix (1, n_features)
        
        # Check if vals_to_plot is (1, n_features)
        if len(vals_to_plot.shape) == 2 and vals_to_plot.shape[0] == 1:
            pass # good
        elif len(vals_to_plot.shape) == 1:
             vals_to_plot = vals_to_plot.reshape(1, -1)
             
        # --- Text Explanation of Impacts ---
        shap_vals_flat = vals_to_plot.flatten()
        
        feature_impacts = []
        for i, feat_name in enumerate(feature_names):
            shap_val = shap_vals_flat[i]
            # Try to get raw value if available, else use preprocessed value
            if raw_feature_values and feat_name in raw_feature_values:
                val = raw_feature_values[feat_name]
                val_str = f"{val:.4f} (raw)"
            else:
                val = X_preprocessed[0, i]
                val_str = f"{val:.4f} (log-proc)"
                
            feature_impacts.append((feat_name, shap_val, val_str))
            
        # Sort by absolute shap value descending
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print(f"  Top factors influencing prediction '{predicted_label}':")
        for i in range(min(5, len(feature_impacts))):
            f_name, s_val, v_str = feature_impacts[i]
            
            # Resolve readable name and evaluation
            meta = FEATURE_METADATA.get(f_name, {})
            readable_name = meta.get("name", f_name)
            description   = meta.get("description", "")
            
            # Helper to get raw numerical value back from v_str or we can pass it in robustly
            # v_str is currently "4.3200 (raw)"
            try:
                raw_val = float(v_str.split()[0])
                evaluation = meta["evaluator"](raw_val) if "evaluator" in meta else ""
                reasoning  = meta["reasoning"](raw_val, s_val) if "reasoning" in meta else ""
            except:
                evaluation = ""
                reasoning  = ""
            
            effect = "supports" if s_val > 0 else "opposes"
            impact_desc = "High impact" if abs(s_val) > 0.1 else "Moderate impact"
            
            # Formatting
            # 1. Speech Speed (Slow) - (2.50 syll./sec)
            #    Description: Speed of talking...
            #    -> This feature supports the prediction...
            
            print(f"    {i+1}. {readable_name}")
            if evaluation:
                print(f"       Value: {evaluation} ({raw_val:.2f} {meta.get('unit','')})")
            else:
                print(f"       Value: {v_str}")
            
            if description:
                print(f"       Info : {description}")
            
            if reasoning:
                print(f"       Reasoning: {reasoning}")
                
            print(f"       Effect: {effect.upper()} prediction of '{predicted_label}' ({impact_desc})")
            print("")

        shap.summary_plot(
            vals_to_plot, 
            X_scaled, 
            feature_names=feature_names, 
            plot_type="bar", 
            show=False,
            max_display=10,
        )
        
        # Add title manually to current axes
        plt.title(f"SHAP: {name} predicting '{predicted_label}'")
        
        out_file = os.path.join(output_dir, f"shap_{name}.png")
        plt.tight_layout()
        plt.savefig(out_file)
        plt.close()
        print(f"  Saved plot to {out_file}")

        return feature_impacts
        
    except Exception as e:
        print(f"  Plotting failed: {e}")
        plt.close()
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Explain predictions for a single audio file.")
    parser.add_argument("--file", required=True, help="Path to input .wav file")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR, help="Directory containing .sav models")
    parser.add_argument("--output_dir", default="explanations", help="Output directory for plots")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.file):
        print(f"Error: File not found: {args.file}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Extract Features
    print(f"Extracting features from {args.file}...")
    try:
        X, raw = extract_features(args.file)
    except Exception as e:
        print(f"Error extracting features: {e}")
        return
        
    print(f"Features extracted successfully. Shape: {X.shape}")
    
    # 2. Load Models
    models = load_models(args.model_dir)
    if not models:
        print("No models loaded. Exiting.")
        return
        
    # 3. Predict and Explain
    results = defaultdict(int)
    global_importance = defaultdict(float)
    
    for name, model in models:
        # Get raw prediction
        try:
            pred = model.predict(X)[0] # sklearn pipeline handles scaling internally
            results[pred] += 1
            print(f"- {name}: {pred}")
            
            # Explain
            # Only explain if it's a tree model or linear model we can handle easily
            impacts = explain_model(name, model, X, FEATURES_FOR_ML, args.output_dir, raw_feature_values=raw)
            
            if impacts:
               # Normalize importance for this model to avoid bias from models with larger raw output scales
               total_abs_impact = sum(abs(s) for _, s, _ in impacts)
               if total_abs_impact > 0:
                   for fname, shap_val, _ in impacts:
                       # Add normalized contribution
                       global_importance[fname] += abs(shap_val) / total_abs_impact
            
        except Exception as e:
            print(f"  Error running {name}: {e}")

    # 4. Ensemble Result
    total_votes = sum(results.values())
    if total_votes > 0:
        winner = max(results, key=results.get)
        confidence = results[winner] / total_votes * 100
        print(f"\nEnsemble Prediction: {winner} (Confidence: {confidence:.1f}%)")

    # 5. Global Feature Importance Summary
    print("\n" + "─"*60)
    print("GLOBAL FEATURE IMPORTANCE SUMMARY (Across all models)")
    print("─"*60)
    print("Score represents the accumulated relative importance across all models.")
    print("For each model, feature impacts are normalized to sum to 1.0.")
    print("A higher score means the feature drives decisions in more models.")
    
    # Sort by importance
    sorted_features = sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Rank':<5} {'Feature':<20} {'Original Name':<20} {'Score':<10} {'Description'}")
    print("-" * 105)
    
    for i, (fname, score) in enumerate(sorted_features):
        readable_name = FEATURE_METADATA.get(fname, {}).get("name", fname)
        desc = FEATURE_METADATA.get(fname, {}).get("description", "")
        # Truncate description if too long
        if len(desc) > 35:
            desc = desc[:32] + "..."
            
        print(f"{i+1:<5} {readable_name:<20} {fname:<20} {score:<10.4f} {desc}")

    print("\nDone. Check output directory for SHAP plots.")

if __name__ == "__main__":
    main()

