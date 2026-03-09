import numpy as np
from qiskit import QuantumCircuit
from config import NUM_QUBITS

def phase_encode(trial):
    # Use first channel for prototype
    channel_signal = trial[0]

    fft_vals = np.fft.fft(channel_signal)
    phases = np.angle(fft_vals)

    qc = QuantumCircuit(NUM_QUBITS)

    for i in range(NUM_QUBITS):
        qc.rz(phases[i], i)

    return qc, phases