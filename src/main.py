import os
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

# V2 Classical and Analysis Imports
from src.features.classical_features import extract_classical_features
from src.analysis.biomarker import detect_biomarker
from src.analysis.statistics import validate_biomarker
from src.analysis.classification import evaluate_classifiers
from src.analysis.cross_subject_validation import perform_cross_subject_validation
from src.analysis.feature_importance import rank_feature_importance
from src.analysis.pca_analysis import perform_pca_analysis
from src.analysis.report import generate_biomarker_report

# Ensure output directory exists early on
os.makedirs("output", exist_ok=True)

quantum_features_list = []
classical_features_list = []
subject_tracker = []

for subject_id in range(1, 6):   # small test range

    rawdata, true_labels = load_subject(subject_id)

    for trial in rawdata:   # trial shape: channels x time

        trial_processed = trial.copy()

        # preprocess all channels
        for ch in range(trial_processed.shape[0]):
            trial_processed[ch] = bandpass_filter(trial_processed[ch])
            trial_processed[ch] = normalize(trial_processed[ch])

        # 1. Quantum processing pipeline
        qc, phases = phase_encode(trial_processed)
        qc = apply_qft(qc)
        statevector = simulate(qc)
        q_features = extract_features(statevector, phases)
        
        # 2. Classical processing pipeline
        c_features = extract_classical_features(trial_processed)

        quantum_features_list.append(q_features)
        classical_features_list.append(c_features)
        subject_tracker.append(subject_id)

X_quantum = np.array(quantum_features_list)
X_classical = np.array(classical_features_list)
subjects = np.array(subject_tracker)

print(f"\\nExtracted Quantum Features Shape: {X_quantum.shape}")
print(f"Extracted Classical Features Shape: {X_classical.shape}")

# Clustering (still run on quantum features to discover clinical profiles)
cluster_labels, model = cluster_features(X_quantum, N_CLUSTERS)

# --- V2 BIOMARKER DISCOVERY ---
try:
    # 1. Detect candidate biomarker
    best_feature_idx, max_diff = detect_biomarker(X_quantum, cluster_labels)
    
    # 2. Statistical validation
    t_stat, p_value = validate_biomarker(X_quantum, cluster_labels, best_feature_idx)
    
    # 3. Model Classification Comparisons
    quantum_metrics = evaluate_classifiers(X_quantum, cluster_labels)
    classical_metrics = evaluate_classifiers(X_classical, cluster_labels)
    
    # 4. Cross-Subject Validation (Generalization capability)
    cv_accuracy = perform_cross_subject_validation(X_quantum, cluster_labels, subjects)
    
    # 5. Feature Importance Rankings
    feature_rankings = rank_feature_importance(X_quantum, cluster_labels)
    
    # 6. PCA Analysis and visualization
    pca_variance = perform_pca_analysis(X_quantum, cluster_labels, output_dir="output")
    
    # 7. Generate Final Comprehensive Report
    generate_biomarker_report(
        clusters=list(set(cluster_labels)), 
        biomarker_idx=best_feature_idx, 
        p_value=p_value, 
        quantum_metrics=quantum_metrics, 
        classical_metrics=classical_metrics,
        cross_val_acc=cv_accuracy, 
        feature_rankings=feature_rankings
    )

except Exception as e:
    import traceback
    print("Could not complete V2 biomarker analysis:")
    traceback.print_exc()