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

all_features = []

for subject_id in range(1, 6):   # Start small (1–5 subjects)
    rawdata, labels = load_subject(subject_id)

    for trial in rawdata:  # trial shape: channels x time
        trial[0] = bandpass_filter(trial[0])
        trial[0] = normalize(trial[0])

        qc, phases = phase_encode(trial)
        qc = apply_qft(qc)

        statevector = simulate(qc)
        features = extract_features(statevector, phases)

        all_features.append(features)

all_features = np.array(all_features)

labels, model = cluster_features(all_features, N_CLUSTERS)

print("Discovered clusters:", set(labels))