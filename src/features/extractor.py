import numpy as np

def extract_features(statevector, phases):
    phase_variance = np.var(phases)
    spectral_energy = np.sum(statevector**2)
    entropy = -np.sum(statevector * np.log(statevector + 1e-10))

    return np.array([phase_variance, spectral_energy, entropy])