"""
Train ML models using the SpeechOcean762 dataset.
Adapts the training pipeline from 'retrain_models.py' to work specifically with
SpeechOcean's directory structure and 'scores.json' ground truth.

Usage:
    python train_speechocean.py --output_dir output/models
    # Or to skip extraction if CSV exists:
    python train_speechocean.py --from_csv speechocean_features.csv --output_dir output/models
"""

import os
import argparse
import json
import pickle
import numpy as np
import pandas as pd
import warnings
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

from parselmouth.praat import run_file
from imblearn.pipeline import Pipeline

# Reuse sklearn imports from retrain_models.py
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, GridSearchCV
)


from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek


# ---------------------------------------------------------------------------
# CONSTANTS & CONFIG
# ---------------------------------------------------------------------------

# Use absolute paths where possible or relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SPEECHOCEAN_ROOT = os.path.join(SCRIPT_DIR, "", "dataset", "audioFiles", "speechocean762")
PRAAT_SCRIPT = os.path.join(SCRIPT_DIR, "", "dataset", "essen", "MLTRNL.praat")

# Columns output by MLTRNL.praat (27 cols)
ALL_COLUMNS = [
    'avepauseduratin', 'avelongpause', 'speakingtot', 'avenumberofwords',
    'articulationrate', 'inpro', 'f1norm', 'mr', 'q25', 'q50', 'q75',
    'std', 'fmax', 'fmin', 'vowelinx1', 'vowelinx2', 'formantmean',
    'formantstd', 'nuofwrds', 'npause', 'ins', 'fillerratio', 'xx',
    'xxx', 'totsco', 'xxban', 'speakingrate'
]

# Features selected for ML (13 cols) - Removing fillerratio to match inference pipeline
FEATURE_NAMES = [
    'avepauseduratin', 'avelongpause', 'speakingtot', 'articulationrate', 'mr',
    'q50', 'std', 'fmax', 'fmin', 'vowelinx2', 'formantmean', 'formantstd', 'ins'
]


# ---------------------------------------------------------------------------
# DATA LOADING - SPEECHOCEAN SPECIFIC
# ---------------------------------------------------------------------------

def score_to_cefr(score):
    """Convert SpeechOcean total score (0-10) to CEFR label."""
    if score <= 1.666:   return "a"
    if score <= 3.333:   return "a1"
    if score <= 5.0:     return "a2"
    if score <= 6.666:   return "b1"
    if score <= 8.333:   return "b2"

    return "c"

def load_speechocean_metadata(root_dir, split='train'):
    """
    Load wav paths and ground-truth scores.
    Returns a list of dicts: {'utt_id': ..., 'wav_path': ..., 'score': ..., 'cefr': ...}
    """
    scores_path = os.path.join(root_dir, "resource", "scores.json")
    wav_scp_path = os.path.join(root_dir, split, "wav.scp")

    if not os.path.exists(scores_path):
        raise FileNotFoundError(f"scores.json not found at {scores_path}")
    if not os.path.exists(wav_scp_path):
        raise FileNotFoundError(f"wav.scp not found at {wav_scp_path}")

    # Load scores
    logger.info(f"Loading scores from {scores_path} ...")
    with open(scores_path, "r", encoding="utf-8") as f:
        scores_data = json.load(f)

    # Load wav paths
    logger.info(f"Loading wav paths from {wav_scp_path} ...")
    dataset = []
    with open(wav_scp_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            utt_id, rel_path = parts[0], parts[1]
            abs_path = os.path.join(root_dir, rel_path)

            if utt_id in scores_data:
                total_score = scores_data[utt_id]['total']
                cefr_label = score_to_cefr(total_score)
                dataset.append({
                    'utt_id': utt_id,
                    'wav_path': abs_path,
                    'score': total_score,
                    'cefr': cefr_label
                })

    print(f"Found {len(dataset)} valid utterances in '{split}' split.")
    return dataset


# ---------------------------------------------------------------------------
# FEATURE EXTRACTION
# ---------------------------------------------------------------------------

def _extract_worker(item):
    """
    Worker function for parallel extraction.
    Returns (item, features_list_or_None).
    """
    utt_data = item
    wav_path = utt_data['wav_path']
    try:
        # We need a directory for TextGrid output, use same dir as wav or temp
        # MLTRNL.praat requires a directory argument for saving textgrids
        wav_dir = os.path.dirname(wav_path)
        
        objects = run_file(
            PRAAT_SCRIPT,
            -20,        # silence_threshold (dB)
            2,          # minimum_dip_between_peaks (dB)
            0.3,        # minimum_pause_duration (s)
            "yes",      # keep_Soundfiles_and_Textgrids
            wav_path,   # soundin
            wav_dir,    # directory (for TextGrid output)
            80,         # minimum_pitch (Hz)
            400,        # maximum_pitch (Hz)
            0.01,       # time_step (s)
            capture_output=True
        )
        z1 = objects[1]
        features = z1.strip().split()
        if len(features) == 27:
            return utt_data, features
        else:
            return utt_data, None # Malformed output
    except Exception as e:
        return utt_data, None # Error

def extract_features_parallel(dataset, max_workers=4):
    """
    Run Praat extraction in parallel.
    Returns DataFrame with features AND metadata.
    """
    logger.info(f"Extracting features for {len(dataset)} files using {max_workers} workers...")
    
    results = []
    futures = {}
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for item in dataset:
            futures[executor.submit(_extract_worker, item)] = item
            
        completed = 0
        for future in as_completed(futures):
            item, feats = future.result()
            completed += 1
            if completed % 50 == 0:
                logger.info(f"  Processed {completed}/{len(dataset)} ...")
                
            if feats is not None:
                # Combine metadata with raw features
                row = item.copy()
                # parsed features as strings, need conversion later
                row['features_raw'] = feats 
                results.append(row)
                
    logger.info(f"Extraction complete. Successful: {len(results)}/{len(dataset)}")
    
    # Expand raw features into columns
    final_rows = []
    for r in results:
        feat_dict = dict(zip(ALL_COLUMNS, r['features_raw']))
        # Remove 'xxx' from feature dict if it conflicts (though we want to keep it as raw)
        combined = {**r, **feat_dict}
        del combined['features_raw']
        final_rows.append(combined)

    df_result = pd.DataFrame(final_rows)
    # Check for likely pitch failure (NaNs often result in 0s later)
    # If Praat returns undefined, it won't be in the 27 columns if split fails,
    # but exact implementation shows it expects 27.
    return df_result


# ---------------------------------------------------------------------------
# DATASET PREPARATION
# ---------------------------------------------------------------------------

def prepare_dataset(df):
    """
    Process raw feature DataFrame into X (features) and y (labels).
    """
    logger.info("\n[PREPROCESSING] Step 1: Preparing dataset for training...")
    
    # Filter out rows where 'xxx' is '0' (indicates Praat script failure/invalid result)
    if 'xxx' in df.columns:
        logger.info("  - Filtering invalid rows (xxx == 0)...")
        initial_count = len(df)
        # Convert to string to handle both numeric 0 and string "0"
        df = df[df['xxx'].astype(str) != '0'].copy()
        logger.info(f"    Dropped {initial_count - len(df)} rows.")

    logger.info("  - Converting feature columns to numeric...")
    # Convert feature columns to numeric
    for col in ALL_COLUMNS:
        if col != 'xxx': # xxx is usually a string label in Praat output
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Check for NaNs which indicate Praat failure (e.g. undefined pitch)
    nan_counts = df[FEATURE_NAMES].isna().sum()
    if nan_counts.sum() > 0:
        logger.warning("\n  [WARNING] NaNs detected in features (likely Praat pitch detection failure):")
        logger.warning(nan_counts[nan_counts > 0])
        logger.warning("  These will be filled with 0.0, which explains why you might see 0 values for fmax/fmin.\n")
            
    logger.info("  - Selecting feature columns...")
    # Select feature columns
    X_df = df[FEATURE_NAMES].copy()
    
    # Replace 0s with NaNs for pitch columns so Imputer can handle them
    pitch_cols = ['fmax', 'fmin', 'q50']
    for col in pitch_cols:
        if col in X_df.columns:
            count_zeros = (X_df[col] == 0).sum()
            if count_zeros > 0:
                logger.info(f"  - Replacing {count_zeros} zeros in '{col}' with NaN for imputation.")
                X_df[col] = X_df[col].replace(0, np.nan)
    
    logger.info("  - Extracting labels...")
    # Labels
    y = df['cefr'].values

    logger.info("  - Applying preprocessing (handling NaNs for PowerTransformer)...")
    # Preprocessing
    # We leave NaNs for the pipeline to handle with SimpleImputer
    X = X_df.values.astype(float)
    
    # Yeo-Johnson can handle positive/negative/zero, but not NaNs.
    # We DO NOT apply nan_to_num here because we want SimpleImputer in the pipeline to do it.
    # exception: infinite values should probably be clipped.
    
    # ALIGNMENT FIX: Use np.log with 1e-3 floor to match spokenlanguageassessment.py
    # PowerTransformer is replaced by this logic to ensure inference compatibility.
    X = np.where(X <= 0, 1e-3, X)
    X = np.log(X)
    X = np.nan_to_num(X, nan=np.nan, posinf=1e3, neginf=-1e3)

    
    logger.info(f"  - Dataset shape: X={X.shape}, y={y.shape}")
    logger.info("  - Label distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for l, c in zip(unique, counts):
        logger.info(f"    {l}: {c} ({c/len(y)*100:.1f}%)")

    return X, y, FEATURE_NAMES


# ---------------------------------------------------------------------------
# TRAINING HELPERS (Adapted from retrain_models.py)
# ---------------------------------------------------------------------------

def get_model_grids():
    """
    Feature mapping based on retrain_models.py but using Grid Search
    Each model is wrapped in a Pipeline with PowerTransformer (Yeo-Johnson) for per-fold scaling.
    Added SimpleImputer to handle NaNs (e.g. from 0-value interpolation of pitch).
    """
    # Common balancing parameters
    balancer_params = {
        'balancer__smote__k_neighbors': [1, 3, 5]
    }

    # Helper to create standard pipeline structure
    def make_pipeline(clf):
        return Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('balancer', SMOTETomek(random_state=42, smote=SMOTE(random_state=42))),
            ('clf', clf)
        ])

    # NOTE: We set n_jobs=1 for internal classifiers to avoid nested parallelism
    # explosion. Parallelism is handled by the outer GridSearchCV.
    return {
        'CART': {
            'model': make_pipeline(DecisionTreeClassifier(random_state=42)),
            'params': {
                **balancer_params,
                'clf__max_depth': [10, 20, None],
                'clf__min_samples_split': [2, 5],
                'clf__min_samples_leaf': [1, 4]
            }
        },
        'KNN': {
            'model': make_pipeline(KNeighborsClassifier(n_jobs=1)),
            'params': {
                **balancer_params,
                'clf__n_neighbors': [3, 5, 9],
                'clf__weights': ['uniform', 'distance']
            }
        },
        'LDA': {
            'model': make_pipeline(LinearDiscriminantAnalysis()),
            'params': {
                **balancer_params,
                'clf__solver': ['lsqr'],
                'clf__shrinkage': [None, 'auto']
            }
        },
        'LR': {
            'model': make_pipeline(LogisticRegression(max_iter=5000, n_jobs=1, random_state=42)),
            'params': {
                **balancer_params,
                'clf__C': [0.1, 1.0, 10.0],
                'clf__solver': ['lbfgs']
            }
        },
        'NB': {
            'model': make_pipeline(GaussianNB()),
            'params': {
                **balancer_params,
                'clf__var_smoothing': [1e-9, 1e-8]
            }
        },
        'SVM': {
            'model': make_pipeline(SVC(random_state=42)),
            'params': {
                **balancer_params,
                'clf__C': [1, 10],
                'clf__gamma': ['scale'],
                'clf__kernel': ['rbf']
            }
        },
        'RF': { 
            'model': make_pipeline(RandomForestClassifier(n_jobs=1, random_state=42)),
            'params': {
                **balancer_params,
                'clf__n_estimators': [100],
                'clf__max_depth': [10, 20],
                'clf__min_samples_split': [2, 5]
            }
        },
        'GB': {
             'model': make_pipeline(HistGradientBoostingClassifier(random_state=42)),
             'params': {
                 **balancer_params,
                 'clf__max_iter': [100, 200],
                 'clf__learning_rate': [0.1, 0.05, 0.01],
                 'clf__max_depth': [3, 5, 7]
             }
        },
        'ETC': {
            'model': make_pipeline(ExtraTreesClassifier(n_jobs=1, random_state=42)),
            'params': {
                **balancer_params,
                'clf__n_estimators': [100],
                'clf__max_depth': [None, 20],
                'clf__min_samples_split': [2, 5]
            }
        },
        # Stacking Classifier (Ensemble of RF, GB, SVC)
        'STACK': {
            'model': make_pipeline(StackingClassifier(
                estimators=[
                    ('rf', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)),
                    ('gb', HistGradientBoostingClassifier(random_state=42)),
                    ('svm', SVC(probability=True, random_state=42))
                ],
                final_estimator=LogisticRegression(),
                n_jobs=1
            )),
            'params': {
                **balancer_params
            }
        }
    }

def train_and_save_models(X, y, feature_names, output_dir, n_jobs=-1):
    os.makedirs(output_dir, exist_ok=True)

    grids = get_model_grids()

    logger.info(f"\n[TRAINING] Step 4: Training models with GridSearchCV and Cross-Validation (n_jobs={n_jobs})...")
    logger.info("  - Scaling (StandardScaler) happens per CV fold after splitting to avoid data leakage.")
    for name, config in grids.items():
        logger.info(f"  - Tuning {name}...")
        base_model = config['model']
        params = config['params']
        
        # GridSearch with CV for hyperparameter tuning (scaling happens per fold in pipeline)
        # Use refit=False to avoid overfitting the final model on whole data for CV scores
        grid = GridSearchCV(
            base_model, 
            params, 
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='f1_macro',
            n_jobs=n_jobs,
            verbose=1, # Increased verbosity to see progress
            pre_dispatch='2*n_jobs', # Limit memory usage by not dispatching too many jobs
            refit=False  # Don't refit on whole data yet
        )
        
        try:
            logger.info(f"    Starting fit for {name} with params grid...")
            grid.fit(X, y)  # Fit on balanced X; pipeline handles scaling per fold
            
            best_params = grid.best_params_
            mean_f1 = grid.best_score_
            std_f1 = grid.cv_results_['std_test_score'][grid.best_index_]
            logger.info(f"    Best params: {best_params}")
            logger.info(f"    CV F1-macro: {mean_f1:.4f} ± {std_f1:.4f}")
            
            # Create best model with best params
            best_model = base_model.set_params(**best_params)
            
            # Compute accuracy CV scores for the best model
            logger.info(f"    Computing accuracy CV for best {name} model...")
            acc_scores = cross_val_score(
                best_model, X, y, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), 
                scoring='accuracy', n_jobs=n_jobs
            )
            mean_acc = acc_scores.mean()
            std_acc = acc_scores.std()
            logger.info(f"    CV Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

            # Now refit the best model on whole data for saving
            logger.info(f"    Refitting best {name} model on full dataset...")
            best_model.fit(X, y)
            
            # Extract scaler from the best pipeline for saving
            scaler = best_model.named_steps['scaler']
            
            # Save the scaler separately for inference compatibility
            with open(os.path.join(output_dir, "scaler.sav"), 'wb') as f:
                pickle.dump(scaler, f)
                
            # Save feature stats
            # Note: PowerTransformer may not have mean_/scale_ attributes exactly like StandardScaler
            # We try to save what's available or skip
            try:
                stats = {
                    'feature_names': feature_names,
                    # PowerTransformer does not strictly have mean_/scale_ for input features
                    # It has lambdas_ and internal standardization.
                    # We save lambdas for reference.
                }
                if hasattr(scaler, 'lambdas_'):
                    stats['lambdas'] = scaler.lambdas_.tolist()
                
                # If standardization is enabled (default), it has an internal _scaler (StandardScaler)
                if hasattr(scaler, '_scaler'):
                     stats['scaler_mean'] = scaler._scaler.mean_.tolist()
                     stats['scaler_std'] = scaler._scaler.scale_.tolist()
                
                with open(os.path.join(output_dir, "feature_stats.json"), 'w') as f:
                    json.dump(stats, f)
            except Exception as e:
                logger.warning(f"    Could not save feature_stats.json: {e}")

            # Save the best model (pipeline with scaler)
            save_path = os.path.join(output_dir, f"{name}_model.sav")
            with open(save_path, 'wb') as f:
                pickle.dump(best_model, f)
            logger.info(f"    Saved to: {save_path}")
            
        except Exception as e:
            logger.error(f"    FAILED to train {name}: {e}")
            
    logger.info(f"\n[TRAINING] Training complete. Models saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train models on SpeechOcean762")
    parser.add_argument("--output_dir", required=True, help="Directory to save models")
    parser.add_argument("--from_csv", help="Load extracted features from CSV instead of running Praat")
    parser.add_argument("--no_balance", action="store_true", help="Skip balancing")
    parser.add_argument("--limit", type=int, help="Limit number of files for testing")
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers for extraction")
    parser.add_argument("--n_jobs", type=int, default=2, help="Number of CPU cores to use. -1 = all, 1 = single core, 2 = two cores, etc.")
    args = parser.parse_args()
    
    logger.info("Starting SpeechOcean762 model training pipeline...")
    
    if args.from_csv:
        logger.info(f"[DATA LOADING] Step 1: Loading features from CSV: {args.from_csv}")
        df = pd.read_csv(args.from_csv)
        logger.info("[PREPROCESSING] Features loaded from CSV.")
    else:
        # Load metadata
        logger.info(f"[DATA LOADING] Step 1: Loading metadata from {SPEECHOCEAN_ROOT}")
        dataset = load_speechocean_metadata(SPEECHOCEAN_ROOT, split='train')
        if args.limit:
            logger.info(f"[DATA LOADING] Limiting to first {args.limit} files")
            dataset = dataset[:args.limit]
            
        # Extract
        logger.info("[FEATURE EXTRACTION] Step 2: Starting feature extraction...")
        df = extract_features_parallel(dataset, max_workers=args.workers)
        
        # Save raw CSV
        os.makedirs(args.output_dir, exist_ok=True)
        csv_save_path = os.path.join(args.output_dir, "speechocean_features.csv")
        df.to_csv(csv_save_path, index=False)
        logger.info(f"[DATA SAVING] Saved raw features to {csv_save_path}")
        
    # Prepare
    logger.info("[PREPROCESSING] Step 3: Preparing dataset...")
    X, y, feature_names = prepare_dataset(df)

    if len(np.unique(y)) < 2:
        logger.error("Error: Need at least 2 classes to train models.")
        return

    # Balance
    # if not args.no_balance:
    #     print("[PREPROCESSING] Step 4: Balancing dataset...")
    #     X, y = balance_dataset(X, y)
    #     print("[PREPROCESSING] Dataset balancing complete.")
    # else:
    #     print("[PREPROCESSING] Dataset balancing skipped (--no_balance flag).")
    
    logger.info("[PREPROCESSING] Step 4: Balancing skipped (Moved to GridSearch pipeline).")

    # Train
    logger.info("[TRAINING] Step 5: Starting model training and evaluation...")
    train_and_save_models(X, y, feature_names, args.output_dir, n_jobs=args.n_jobs)

if __name__ == "__main__":
    main()

