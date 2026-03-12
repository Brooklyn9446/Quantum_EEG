import numpy as np

def extract_features(statevector, phases):
    sv_data = np.abs(np.asarray(statevector))
    phase_variance = np.var(phases)
    spectral_energy = np.sum(sv_data**2)
    entropy = -np.sum(sv_data * np.log(sv_data + 1e-10))

    return np.array([phase_variance, spectral_energy, entropy])