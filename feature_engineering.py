import pandas as pd
import numpy as np
from scipy.signal import welch, find_peaks
from scipy.stats import skew, kurtosis

FS = 250

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45)
}


# ======================
# helper functions
# ======================

def compute_psd(signal):
    freqs, psd = welch(signal, fs=FS)
    return freqs, psd


def bandpowers_from_psd(freqs, psd):
    bandpowers = {}
    for band_name, (fmin, fmax) in BANDS.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        bandpowers[band_name] = np.trapz(psd[mask], freqs[mask])
    return bandpowers


def spectral_entropy(psd):
    psd_norm = psd / (np.sum(psd) + 1e-10)
    return -np.sum(psd_norm * np.log(psd_norm + 1e-10))


def signal_entropy(signal):
    hist, _ = np.histogram(signal, bins=50, density=True)
    hist = hist + 1e-10
    return -np.sum(hist * np.log(hist))


def hjorth_parameters(signal):
    d1 = np.diff(signal)
    d2 = np.diff(d1)

    var0 = np.var(signal)
    var1 = np.var(d1)
    var2 = np.var(d2)

    activity = var0
    mobility = np.sqrt(var1 / var0) if var0 > 0 else 0
    complexity = np.sqrt(var2 / var1) / mobility if var1 > 0 and mobility > 0 else 0

    return activity, mobility, complexity


# ======================
# feature extraction
# ======================

def extract_channel_features(signal, ch_name):
    features = {}
    signal = np.asarray(signal)

    # ---------- basic stats ----------
    features["mean"] = np.mean(signal)
    features["std"] = np.std(signal)
    features["var"] = np.var(signal)
    features["min"] = np.min(signal)
    features["max"] = np.max(signal)
    features["skew"] = skew(signal)
    features["kurtosis"] = kurtosis(signal)
    features["rms"] = np.sqrt(np.mean(signal**2))

    # ---------- percentiles ----------
    features["p10"] = np.percentile(signal, 10)
    features["p25"] = np.percentile(signal, 25)
    features["p75"] = np.percentile(signal, 75)
    features["p90"] = np.percentile(signal, 90)
    features["iqr"] = features["p75"] - features["p25"]

    # ---------- signal shape ----------
    mean_abs = np.mean(np.abs(signal)) + 1e-6
    features["crest_factor"] = np.max(np.abs(signal)) / (features["rms"] + 1e-6)
    features["shape_factor"] = features["rms"] / mean_abs
    features["impulse_factor"] = np.max(np.abs(signal)) / mean_abs

    # ---------- signal features ----------
    features["zero_crossings"] = ((signal[:-1] * signal[1:]) < 0).sum()
    features["energy"] = np.sum(signal**2)

    peaks, _ = find_peaks(signal)
    features["num_peaks"] = len(peaks)

    # ---------- autocorrelation ----------
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[len(autocorr)//2:]

    if len(autocorr) > 50:
        features["autocorr_1"] = autocorr[1]
        features["autocorr_10"] = autocorr[10]
        features["autocorr_50"] = autocorr[50]
    else:
        features["autocorr_1"] = 0
        features["autocorr_10"] = 0
        features["autocorr_50"] = 0

    # ---------- PSD + bandpower ----------
    freqs, psd = compute_psd(signal)
    bandpowers = bandpowers_from_psd(freqs, psd)

    total_power = sum(bandpowers.values()) + 1e-10

    for b, val in bandpowers.items():
        features[f"bandpower_{b}"] = val
        features[f"rel_bandpower_{b}"] = val / total_power

    # ---------- band ratios ----------
    features["theta_alpha_ratio"] = bandpowers["theta"] / (bandpowers["alpha"] + 1e-6)
    features["delta_beta_ratio"] = bandpowers["delta"] / (bandpowers["beta"] + 1e-6)
    features["alpha_beta_ratio"] = bandpowers["alpha"] / (bandpowers["beta"] + 1e-6)

    # ---------- entropy ----------
    features["spectral_entropy"] = spectral_entropy(psd)
    features["signal_entropy"] = signal_entropy(signal)

    # ---------- Hjorth ----------
    activity, mobility, complexity = hjorth_parameters(signal)
    features["hjorth_activity"] = activity
    features["hjorth_mobility"] = mobility
    features["hjorth_complexity"] = complexity

    # ---------- ECG specific ----------
    if ch_name == "ECG":
        peaks, _ = find_peaks(signal, distance=FS * 0.6)

        if len(peaks) > 2:
            rr = np.diff(peaks) / FS
            features["hr_mean"] = 60 / (np.mean(rr) + 1e-6)
            features["hr_std"] = np.std(rr)
            features["rmssd"] = np.sqrt(np.mean(np.diff(rr)**2))
        else:
            features["hr_mean"] = 0
            features["hr_std"] = 0
            features["rmssd"] = 0

    # ---------- EDA specific ----------
    if ch_name == "EDA":
        x = np.arange(len(signal))
        slope = np.polyfit(x, signal, 1)[0]

        features["eda_mean"] = np.mean(signal)
        features["eda_slope"] = slope
        features["eda_diff_mean"] = np.mean(np.diff(signal))

    return features


# ======================
# main extraction
# ======================

def extract_features(df):

    feature_rows = []
    channels = [c for c in df.columns if c != "ID"]

    for segment_id, segment in df.groupby("ID"):

        row_features = {"ID": segment_id}

        # ---------- per-channel features ----------
        for ch in channels:
            signal = segment[ch].values
            ch_features = extract_channel_features(signal, ch)

            for fname, value in ch_features.items():
                row_features[f"{ch}_{fname}"] = value

        # ---------- cross-channel correlations (selected) ----------
        try:
            row_features["EEG_CZ_FP1_corr"] = np.corrcoef(
                segment["EEG_CZ"], segment["EEG_FP1"]
            )[0, 1]

            row_features["EEG_CZ_OZ_corr"] = np.corrcoef(
                segment["EEG_CZ"], segment["EEG_OZ"]
            )[0, 1]

            row_features["EEG_FP1_FP2_corr"] = np.corrcoef(
                segment["EEG_FP1"], segment["EEG_FP2"]
            )[0, 1]
        except:
            row_features["EEG_CZ_FP1_corr"] = 0
            row_features["EEG_CZ_OZ_corr"] = 0
            row_features["EEG_FP1_FP2_corr"] = 0

        feature_rows.append(row_features)

    return pd.DataFrame(feature_rows)


# ======================
# usage
# ======================

data = pd.read_csv('combined_data_df.csv', index_col=0)
labels = pd.read_csv('combined_labels.csv', index_col=0)
test_data = pd.read_csv('test/data.csv')

features = extract_features(data)
dataset = features.merge(labels, on="ID")

dataset.to_csv("engineered_features_df_v2.csv", index=False)

test_features = extract_features(test_data)
test_features.to_csv('test_engineered_features_v2.csv', index=False)