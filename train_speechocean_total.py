"""
Train Regression Models using the SpeechOcean762 dataset (Total Score).
Adapts the training pipeline to predict the total score (0-10) directly.

Usage:
    python train_speechocean_total.py --output_dir output/models_reg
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
from sklearn.pipeline import Pipeline

# Regression imports
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import (
    ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, StackingRegressor
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    cross_val_score, KFold, GridSearchCV
)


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

def load_speechocean_metadata(root_dir, split='train'):
    """
    Load wav paths and ground-truth scores.
    Returns a list of dicts: {'utt_id': ..., 'wav_path': ..., 'score': ...}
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
                dataset.append({
                    'utt_id': utt_id,
                    'wav_path': abs_path,
                    'score': total_score,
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
    return df_result


# ---------------------------------------------------------------------------
# DATASET PREPARATION
# ---------------------------------------------------------------------------

def prepare_dataset(df):
    """
    Process raw feature DataFrame into X (features) and y (scores).
    """
    logger.info("\n[PREPROCESSING] Step 1: Preparing dataset for training (Regression)...")

    # Filter out rows where 'xxx' is '0'
    if 'xxx' in df.columns:
        logger.info("  - Filtering invalid rows (xxx == 0)...")
        initial_count = len(df)
        df = df[df['xxx'].astype(str) != '0'].copy()
        logger.info(f"    Dropped {initial_count - len(df)} rows.")

    logger.info("  - Converting feature columns to numeric...")
    for col in ALL_COLUMNS:
        if col != 'xxx':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Check for NaNs
    nan_counts = df[FEATURE_NAMES].isna().sum()
    if nan_counts.sum() > 0:
        logger.warning("\n  [WARNING] NaNs detected in features.")

    logger.info("  - Selecting feature columns...")
    X_df = df[FEATURE_NAMES].copy()

    # Replace 0s with NaNs for pitch columns
    pitch_cols = ['fmax', 'fmin', 'q50']
    for col in pitch_cols:
        if col in X_df.columns:
            count_zeros = (X_df[col] == 0).sum()
            if count_zeros > 0:
                logger.info(f"  - Replacing {count_zeros} zeros in '{col}' with NaN for imputation.")
                X_df[col] = X_df[col].replace(0, np.nan)

    logger.info("  - Extracting target variable (Total Score)...")
    y = df['score'].values.astype(float) # Target is now the score

    logger.info("  - Applying preprocessing (handling NaNs for PowerTransformer)...")
    X = X_df.values.astype(float)

    # ALIGNMENT FIX: Use np.log with 1e-3 floor
    X = np.where(X <= 0, 1e-3, X)
    X = np.log(X)
    X = np.nan_to_num(X, nan=np.nan, posinf=1e3, neginf=-1e3)

    logger.info(f"  - Dataset shape: X={X.shape}, y={y.shape}")
    logger.info(f"  - Score statistics: Min={y.min():.2f}, Max={y.max():.2f}, Mean={y.mean():.2f}, Std={y.std():.2f}")

    return X, y, FEATURE_NAMES


# ---------------------------------------------------------------------------
# TRAINING HELPERS
# ---------------------------------------------------------------------------

def get_regressor_grids():
    """
    Defines regression models with Grid Search parameters.
    """
    # Helper to create standard pipeline structure
    def make_pipeline(reg):
        return Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            # No SMOTE for regression
            ('reg', reg)
        ])

    return {
        'CART': {
            'model': make_pipeline(DecisionTreeRegressor(random_state=42)),
            'params': {
                'reg__max_depth': [5, 10, 20, None],
                'reg__min_samples_split': [2, 5, 10],
                'reg__min_samples_leaf': [1, 2, 4]
            }
        },
        'KNN': {
            'model': make_pipeline(KNeighborsRegressor(n_jobs=1)),
            'params': {
                'reg__n_neighbors': [3, 5, 9, 15],
                'reg__weights': ['uniform', 'distance']
            }
        },
        'LR': {
            'model': make_pipeline(Ridge(random_state=42)), # Use Ridge for regularization
            'params': {
                'reg__alpha': [0.1, 1.0, 10.0]
            }
        },
        'SVM': {
            'model': make_pipeline(SVR()),
            'params': {
                'reg__C': [0.1, 1, 10, 100],
                'reg__gamma': ['scale', 'auto'],
                'reg__kernel': ['rbf']
            }
        },
        'RF': {
            'model': make_pipeline(RandomForestRegressor(n_jobs=1, random_state=42)),
            'params': {
                'reg__n_estimators': [100],
                'reg__max_depth': [10, 20, None],
                'reg__min_samples_split': [2, 5]
            }
        },
        'GB': {
             'model': make_pipeline(HistGradientBoostingRegressor(random_state=42)),
             'params': {
                 'reg__max_iter': [100, 200],
                 'reg__learning_rate': [0.1, 0.05, 0.01],
                 'reg__max_depth': [3, 5, 7]
             }
        },
        'ETC': {
            'model': make_pipeline(ExtraTreesRegressor(n_jobs=1, random_state=42)),
            'params': {
                'reg__n_estimators': [100],
                'reg__max_depth': [None, 20],
                'reg__min_samples_split': [2, 5]
            }
        },
        # Stacking Regressor
        'STACK': {
            'model': make_pipeline(StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=1)),
                    ('gb', HistGradientBoostingRegressor(random_state=42)),
                    ('svm', SVR())
                ],
                final_estimator=Ridge(),
                n_jobs=1
            )),
            'params': {
            }
        }
    }

def train_and_save_models(X, y, feature_names, output_dir, n_jobs=-1):
    os.makedirs(output_dir, exist_ok=True)

    grids = get_regressor_grids()

    logger.info(f"\n[TRAINING] Step 4: Training REGRESSION models with GridSearchCV (n_jobs={n_jobs})...")

    for name, config in grids.items():
        logger.info(f"  - Tuning {name}...")
        base_model = config['model']
        params = config['params']

        # GridSearch with KFold for regression
        grid = GridSearchCV(
            base_model,
            params,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring='neg_mean_squared_error', # Maximize (least negative) MSE
            n_jobs=n_jobs,
            verbose=1,
            pre_dispatch='2*n_jobs',
            refit=False
        )

        try:
            logger.info(f"    Starting fit for {name} with params grid...")
            grid.fit(X, y)

            best_params = grid.best_params_
            best_nmse = grid.best_score_
            std_nmse = grid.cv_results_['std_test_score'][grid.best_index_]
            logger.info(f"    Best params: {best_params}")
            logger.info(f"    CV Neg-MSE: {best_nmse:.4f} ± {std_nmse:.4f} (RMSE: {np.sqrt(-best_nmse):.4f})")

            # Create best model with best params
            best_model = base_model.set_params(**best_params)

            # Compute R2 CV scores
            logger.info(f"    Computing R2 score CV for best {name} model...")
            r2_scores = cross_val_score(
                best_model, X, y,
                cv=KFold(n_splits=5, shuffle=True, random_state=42),
                scoring='r2', n_jobs=n_jobs
            )
            mean_r2 = r2_scores.mean()
            std_r2 = r2_scores.std()
            logger.info(f"    CV R2: {mean_r2:.4f} ± {std_r2:.4f}")

            # Refit on whole data
            logger.info(f"    Refitting best {name} model on full dataset...")
            best_model.fit(X, y)

            # Extract scaler from the best pipeline
            scaler = best_model.named_steps['scaler']

            # Save the scaler separately
            with open(os.path.join(output_dir, "scaler.sav"), 'wb') as f:
                pickle.dump(scaler, f)

            # Save feature stats
            try:
                stats = {
                    'feature_names': feature_names,
                }
                if hasattr(scaler, 'var_'): # StandardScaler has mean_ and var_ (scale_ is sqrt(var_))
                     stats['scaler_mean'] = scaler.mean_.tolist()
                     stats['scaler_std'] = scaler.scale_.tolist()

                with open(os.path.join(output_dir, "feature_stats.json"), 'w') as f:
                    json.dump(stats, f)
            except Exception as e:
                logger.warning(f"    Could not save feature_stats.json: {e}")

            # Save the best model, use _reg suffix to distinguish
            save_path = os.path.join(output_dir, f"{name}_reg_model.sav")
            with open(save_path, 'wb') as f:
                pickle.dump(best_model, f)
            logger.info(f"    Saved to: {save_path}")

        except Exception as e:
            logger.error(f"    FAILED to train {name}: {e}")

    logger.info(f"\n[TRAINING] Training complete. Models saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train regression models on SpeechOcean762 (Total Score)")
    parser.add_argument("--output_dir", required=True, help="Directory to save models")
    parser.add_argument("--from_csv", help="Load extracted features from CSV instead of running Praat")
    parser.add_argument("--limit", type=int, help="Limit number of files for testing")
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers for extraction")
    parser.add_argument("--n_jobs", type=int, default=2, help="Number of CPU cores to use. -1 = all, 1 = single core.")
    args = parser.parse_args()

    logger.info("Starting SpeechOcean762 Regression Model Training Pipeline...")

    if args.from_csv:
        logger.info(f"[DATA LOADING] Step 1: Loading features from CSV: {args.from_csv}")
        df = pd.read_csv(args.from_csv)
    else:
        logger.info(f"[DATA LOADING] Step 1: Loading metadata from {SPEECHOCEAN_ROOT}")
        dataset = load_speechocean_metadata(SPEECHOCEAN_ROOT, split='train')
        if args.limit:
            dataset = dataset[:args.limit]

        logger.info("[FEATURE EXTRACTION] Step 2: Starting feature extraction...")
        df = extract_features_parallel(dataset, max_workers=args.workers)

        os.makedirs(args.output_dir, exist_ok=True)
        csv_save_path = os.path.join(args.output_dir, "speechocean_features.csv")
        df.to_csv(csv_save_path, index=False)

    logger.info("[PREPROCESSING] Step 3: Preparing dataset...")
    X, y, feature_names = prepare_dataset(df)

    logger.info("[TRAINING] Step 5: Starting model training and evaluation...")
    train_and_save_models(X, y, feature_names, args.output_dir, n_jobs=args.n_jobs)

if __name__ == "__main__":
    main()
