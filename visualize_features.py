import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import argparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Features selected for ML (13 cols) - Used in train_speechocean.py
FEATURE_NAMES = [
    'avepauseduratin', 'avelongpause', 'speakingtot', 'articulationrate', 'mr',
    'q50', 'std', 'fmax', 'fmin', 'vowelinx2', 'formantmean', 'formantstd', 'ins'
]

def visualize_features(csv_path: str, output_dir: str):
    """
    Visualizes features from the given CSV file.
    """
    if not os.path.exists(csv_path):
        logging.error(f"Error: CSV file not found at {csv_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Filter columns to only include training features and targets (score, cefr)
    cols_to_keep = FEATURE_NAMES + ['score', 'cefr']
    # Check which columns are actually present in the dataframe
    present_cols = [c for c in cols_to_keep if c in df.columns]
    
    if len(present_cols) < len(cols_to_keep):
         missing = set(cols_to_keep) - set(present_cols)
         logging.warning(f"Some features are missing from the CSV: {missing}")

    df = df[present_cols]
    logging.info(f"Filtered dataframe to keep only training features: {len(df.columns)} columns.")

    # 1. Visualize Score Distribution
    plt.figure(figsize=(10, 6))
    if 'score' in df.columns:
        sns.histplot(df['score'], kde=True, bins=20)
        plt.title('Distribution of Scores')
        plt.xlabel('Score')
        plt.ylabel('Frequency')
        plt.savefig(os.path.join(output_dir, 'score_distribution.png'))
        plt.close()
        logging.info("Saved score_distribution.png")

    # 2. Visualize CEFR Distribution
    plt.figure(figsize=(10, 6))
    if 'cefr' in df.columns:
        sns.countplot(x='cefr', data=df, order=sorted(df['cefr'].unique()))
        plt.title('Distribution of CEFR Levels')
        plt.xlabel('CEFR Level')
        plt.ylabel('Count')
        plt.savefig(os.path.join(output_dir, 'cefr_distribution.png'))
        plt.close()
        logging.info("Saved cefr_distribution.png")

    # 3. Correlation Matrix
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    # Drop columns that are identifiers or not features if needed
    cols_to_drop = ['utt_id', 'wav_path']
    # Also drop 'score' from features if we want feature-feature correlation, 
    # but usually it's good to see correlation with score too.
    # Let's drop non-feature columns if they exist in numeric_df (unlikely for ID/path but good to be safe)
    clean_numeric_df = numeric_df.drop(columns=[c for c in cols_to_drop if c in numeric_df.columns])

    # Calculate correlation matrix
    corr_matrix = clean_numeric_df.corr()

    plt.figure(figsize=(16, 12))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_correlation.png'))
    plt.close()
    logging.info("Saved feature_correlation.png")

    # 4. Correlation with Score
    if 'score' in clean_numeric_df.columns:
        score_corr = clean_numeric_df.corr()['score'].sort_values(ascending=False)
        # Drop the score itself
        score_corr = score_corr.drop('score', errors='ignore')
        
        plt.figure(figsize=(12, 8))
        score_corr.plot(kind='bar')
        plt.title('Feature Correlation with Score')
        plt.ylabel('Correlation Coefficient')
        plt.xlabel('Features')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_score_correlation.png'))
        plt.close()
        logging.info("Saved feature_score_correlation.png")
        
        # 5. Top 5 Features vs Score (Scatter Plot)
        top_features = score_corr.abs().nlargest(5).index
        for feature in top_features:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=df, x=feature, y='score', hue='cefr', palette='viridis', alpha=0.6)
            plt.title(f'{feature} vs Score')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'scatter_{feature}_vs_score.png'))
            plt.close()
            logging.info(f"Saved scatter_{feature}_vs_score.png")

    # 6. Feature Distributions (Histograms and Box Plots)
    # create a subdirectory for individual feature plots to avoid clutter
    feature_dist_dir = os.path.join(output_dir, 'feature_distributions')
    os.makedirs(feature_dist_dir, exist_ok=True)
    
    # We iterate over features that are actually in the dataframe
    actual_features = [f for f in FEATURE_NAMES if f in df.columns]

    logging.info(f"Generating distribution plots for {len(actual_features)} features...")

    for feature in actual_features:
        # Histogram
        plt.figure(figsize=(8, 6))
        sns.histplot(df[feature], kde=True)
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(os.path.join(feature_dist_dir, f'hist_{feature}.png'))
        plt.close()
        
        # Box Plot by CEFR
        if 'cefr' in df.columns:
            plt.figure(figsize=(8, 6))
            sns.boxplot(x='cefr', y=feature, data=df, order=sorted(df['cefr'].unique()))
            plt.title(f'{feature} by CEFR Level')
            plt.xlabel('CEFR Level')
            plt.ylabel(feature)
            plt.tight_layout()
            plt.savefig(os.path.join(feature_dist_dir, f'boxplot_cefr_{feature}.png'))
            plt.close()

    logging.info(f"Saved feature distribution plots to {feature_dist_dir}")

    logging.info(f"All visualizations saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize features from a CSV file.")
    parser.add_argument("--csv_path", type=str, help="Path to the CSV file containing features.", default=None)
    parser.add_argument("--output_dir", type=str, help="Directory to save visualizations.", default=None)
    
    args = parser.parse_args()

    # Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    csv_path = args.csv_path
    if csv_path is None:
        # Default path relative to script_dir
        # Try both common locations based on workspace info
        potential_paths = [
            os.path.join(script_dir, 'dataset', 'essen', 'models', 'speechocean_features.csv'),
            os.path.join(script_dir, 'Speechat', 'dataset', 'essen', 'models', 'speechocean_features.csv')
        ]
        
        for p in potential_paths:
            if os.path.exists(p):
                csv_path = p
                break
        
        if csv_path is None:
             # Fallback to the one from attached context, assuming relative to project root if running from root
             csv_path = os.path.join(script_dir, 'dataset', 'essen', 'models', 'speechocean_features.csv')

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(script_dir, 'visualizations', 'training_features')

    logging.info(f"Using CSV file: {csv_path}")
    logging.info(f"Output directory: {output_dir}")

    visualize_features(csv_path, output_dir)
