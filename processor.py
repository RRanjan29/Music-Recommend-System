import os
import logging
import pandas as pd
from tqdm import tqdm
from feature_utils import FEATURE_COLUMNS, extract_audio_features

# --- PATH CONFIGURATION ---
AUDIO_DIR = 'fma_small'  # Folder containing 000, 001, etc.
OUTPUT_FILE = 'audio_features.csv'
LOG_FILE = 'feature_extraction.log'

def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, encoding='utf-8')
        ]
    )

def main():
    configure_logging()
    logger = logging.getLogger(__name__)

    print("--- Starting Feature Extraction ---")
    print("This may take 15-30 minutes. Go grab a coffee!")
    
    # 1. Find all MP3 files
    files_to_process = []
    for root, dirs, files in os.walk(AUDIO_DIR):
        for file in files:
            if file.endswith('.mp3'):
                files_to_process.append(os.path.join(root, file))

    if not files_to_process:
        print("Error: No MP3 files found in 'fma_small'. Check your folder structure.")
        return

    # 2. Process them
    data = []
    failed_files = 0
    for file_path in tqdm(files_to_process):
        try:
            track_id = int(os.path.basename(file_path).replace('.mp3', ''))
            features = extract_audio_features(file_path, duration=30)
            row = [track_id] + features.tolist()
            data.append(row)
        except Exception as exc:
            failed_files += 1
            logger.warning("Failed to process %s: %s", file_path, exc)
            continue

    if not data:
        print("No features extracted. Exiting.")
        return

    # 3. Save to CSV
    col_names = ['track_id'] + FEATURE_COLUMNS
    df = pd.DataFrame(data, columns=col_names)
    df.set_index('track_id', inplace=True)
    df.to_csv(OUTPUT_FILE)
    print(f"Done! Saved features for {len(df)} tracks to {OUTPUT_FILE}")
    logger.info("Feature extraction complete. Success: %d, Failed: %d", len(df), failed_files)
    if failed_files:
        logger.info("Inspect %s for details on failed files.", LOG_FILE)

if __name__ == "__main__":
    main()

# python -m streamlit run music_recommender/app.py
