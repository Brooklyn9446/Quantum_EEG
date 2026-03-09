from qiskit.circuit.library import QFT

def apply_qft(qc):
    qft = QFT(len(qc.qubits))
    qc.append(qft, qc.qubits)
    return qc