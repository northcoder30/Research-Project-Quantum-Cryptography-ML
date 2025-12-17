from qiskit import QuantumCircuit
import numpy as np
import numpy.typing as npt

# Encode the bits in Alice's bases.
def encode_message(bits, bases):
    circuits = []
    for i in range(len(bits)):
        bit = bits[i]
        basis = bases[i]

        qc = QuantumCircuit(1, 1)
        # Z-basis (0): 0 -> |0>, 1 -> |1>
        if basis == 0:
            if bit == 1:
                qc.x(0)
        # X-basis (1): 0 -> |+>, 1 -> |->
        else:
            if bit == 0:
                qc.h(0)
            else:
                qc.x(0)
                qc.h(0)
        circuits.append(qc)
    return circuits

# Bob's measurement function
def measure_message(circuits, bases):
    measured_circuits = []
    for qc, basis in zip(circuits, bases):
        measured_qc = qc.copy()
        if basis == 1:  # For X-basis, apply H before measurement
            measured_qc.h(0)
        measured_qc.measure(0, 0)
        measured_circuits.append(measured_qc)
    return measured_circuits

# Sifting function to get the final key
def remove_garbage(a_bases, b_bases, bits):
    return np.array([bit for i, bit in enumerate(bits) if a_bases[i] == b_bases[i]], dtype=np.uint8)