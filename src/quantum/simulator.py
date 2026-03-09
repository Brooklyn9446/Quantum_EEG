from qiskit import transpile
from qiskit_aer import AerSimulator

def simulate(qc):
    simulator = AerSimulator(method="statevector")  

    compiled_circuit = transpile(qc, simulator)

    result = simulator.run(compiled_circuit).result()

    statevector = result.get_statevector()

    return statevector