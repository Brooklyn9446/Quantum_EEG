from qiskit import transpile
from qiskit_aer import AerSimulator

def simulate(qc):
    simulator = AerSimulator(method="statevector")
    
    qc_copy = qc.copy()
    qc_copy.save_statevector()

    compiled_circuit = transpile(qc_copy, simulator)

    result = simulator.run(compiled_circuit).result()

    statevector = result.get_statevector()

    return statevector