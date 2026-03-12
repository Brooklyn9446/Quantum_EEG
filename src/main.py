import numpy as np
from config import N_CLUSTERS

from src.data_loader.loader import load_subject
from src.preprocessing.filter import bandpass_filter
from src.preprocessing.normalization import normalize

from src.quantum.encoder import phase_encode
from src.quantum.qft_module import apply_qft
from src.quantum.simulator import simulate

from src.features.extractor import extract_features
from src.clustering.cluster import cluster_features

from src.analysis.biomarker import detect_biomarker
from src.analysis.statistics import validate_biomarker
from src.analysis.visualization import plot_biomarker


all_features = []

for subject_id in range(1, 6):   # small test range

    rawdata, true_labels = load_subject(subject_id)

    for trial in rawdata:   # trial shape: channels x time

        trial_processed = trial.copy()

        # preprocess all channels
        for ch in range(trial_processed.shape[0]):
            trial_processed[ch] = bandpass_filter(trial_processed[ch])
            trial_processed[ch] = normalize(trial_processed[ch])

        # quantum encoding
        qc, phases = phase_encode(trial_processed)

        qc = apply_qft(qc)

        statevector = simulate(qc)

        features = extract_features(statevector, phases)

        all_features.append(features)


all_features = np.array(all_features)

cluster_labels, model = cluster_features(all_features, N_CLUSTERS)

print("Discovered clusters:", set(cluster_labels))

# --- Biomarker Discovery ---
print("\n--- Biomarker Analysis ---")
try:
    # 1. Detect candidate biomarker
    best_feature_idx, max_diff = detect_biomarker(all_features, cluster_labels)
    print(f"Candidate biomarker identified at feature index: {best_feature_idx}")
    print(f"Absolute mean difference between main clusters: {max_diff:.4f}")
    
    # 2. Statistical validation
    t_stat, p_value = validate_biomarker(all_features, cluster_labels, best_feature_idx)
    print(f"T-statistic: {t_stat:.4f}")
    print(f"P-value: {p_value:.4e}")
    if p_value < 0.05:
        print("Result: Feature is statistically significant (p < 0.05)")
    else:
        print("Result: Feature does NOT reach statistical significance (p >= 0.05)")
        
    # 3. Visualization
    plot_biomarker(all_features, cluster_labels, best_feature_idx)

except Exception as e:
    print("Could not complete biomarker analysis:", e)