import librosa
import numpy as np

N_MFCC = 13
N_CONTRAST = 7
FEATURE_DIM = N_MFCC + 1 + N_CONTRAST
FEATURE_COLUMNS = [f"feat_{i}" for i in range(FEATURE_DIM)]


def extract_audio_features(file_path, duration=30):
    """Extract a compact feature vector from an audio file."""
    y, sr = librosa.load(file_path, duration=duration)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = np.mean(centroid)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)

    features = np.hstack([mfcc_mean, centroid_mean, contrast_mean])
    return features
