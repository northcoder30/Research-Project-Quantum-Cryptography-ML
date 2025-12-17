from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import numpy as np
import os
import time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import pickle

from utils import encode_message, measure_message, remove_garbage

# NTIA Gilbert–Elliott model
# https://github.com/NTIA/gilbert-elliot-model
import gilbert_elliot_model as ge


#########################################################################
#                       Sampling and noise helpers                      #
#########################################################################
def sample_depol_and_misalignment(rng):
    depol_p = rng.uniform(0.0005, 0.012)
    misalign_dev = rng.uniform(0.004, 0.018)  # radians (~0.23°–1.03°)
    return depol_p, misalign_dev


def sample_ge_params(rng, high_qber_mode):
    regime = rng.choice(["clean", "normal", "stress"], p=[0.35, 0.50, 0.15]) # Used for first 200k samples
    if high_qber_mode:
        regime = rng.choice(["clean", "normal", "stress"], p=[0.01, 0.19, 0.80]) # Used for second 300k high qber samples

    if regime == "clean":
        # Spend little time in Bad; when Bad, it's only mildly worse.
        p = rng.uniform(0.010, 0.040)   # Good run about 25–100 bits)
        r = rng.uniform(0.150, 0.350)   # Bad run about 3–7  bits)
        k = rng.uniform(0.9990, 0.9995) # Good error 0.05–0.10%
        h = rng.uniform(0.930, 0.980)   # Bad error 2–7%

    elif regime == "normal":
        # Your previous “normal” feel, centered around a few % QBER
        p = rng.uniform(0.030, 0.100)   # Good runs about 10–33 bits
        r = rng.uniform(0.080, 0.180)   # Bad runs about 6–12  bits
        k = rng.uniform(0.9950, 0.9990) # Good error 0.10–0.50%
        h = rng.uniform(0.800, 0.900)   # Bad error 10–20%

    else:  # stress
        # More time in Bad and/or harsher Bad
        p = rng.uniform(0.080, 0.180)   # Good runs about 6–12 bits
        r = rng.uniform(0.050, 0.120)   # Bad  runs about 8–20 bits
        k = rng.uniform(0.9900, 0.9960) # Good error 0.4–1.0%
        h = rng.uniform(0.700, 0.850)   # Bad error 15–30%

    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    r = float(np.clip(r, 1e-6, 1 - 1e-6))
    k = float(np.clip(k, 0.0, 1.0))
    h = float(np.clip(h, 0.0, 1.0))

    return p, r, k, h

# This will apply the following noises:
#   1. Depolarisation
#   2. Misalignment
#   3. Burst errors
def generate_noisy_qkd_sample(
    n_bits=100,
    misalignment_std_dev=0.05,
    depolarizing_prob=0.01,
    p=0.08, r=0.10, k=0.995, h=0.85,
    seed=None
):
    rng = np.random.default_rng(seed)

    # 1) Channel depolarisation (constant per sample)
    noise_model = NoiseModel()
    depol_error = depolarizing_error(depolarizing_prob, 1)
    noise_model.add_all_qubit_quantum_error(depol_error, ['id'])

    noisy_simulator = AerSimulator(
        noise_model=noise_model,
        max_parallel_threads=os.cpu_count()
    )

    # 2) Alice prepares random bits/bases & applies small misalignment per qubit
    alice_bits  = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    alice_bases = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    message_circuits = encode_message(alice_bits, alice_bases)

    # 3) Misalignment applied
    for qc in message_circuits:
        angle = rng.normal(0.0, misalignment_std_dev)
        qc.ry(float(angle), 0)
        qc.id(0)  # so depol hits each qubit

    # 4) Bob measures (random bases)
    bob_bases = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    bob_circuits = measure_message(message_circuits, bob_bases)

    # 5) Run on the simulator
    transpiled_circuits = transpile(bob_circuits, noisy_simulator, optimization_level=0)
    result = noisy_simulator.run(transpiled_circuits, shots=1).result()

    # 6) The bits have travelled to Bob's end BEFORE sifting
    bob_measured_bits = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        counts = result.get_counts(i)
        bob_measured_bits[i] = int(list(counts.keys())[0])

    # 5) Burst errors have occurd by the time qbits reach Bob BEFORE sifting
    errs = np.array(ge.simulate({"p": p, "r": r, "k": k, "h": h}, n_obs=n_bits), dtype=np.uint8)
    if errs.any():
        bob_measured_bits ^= errs

    # 7) Alice and Bob calculate the final sifted keys
    alice_key = remove_garbage(alice_bases, bob_bases, alice_bits)
    bob_key   = remove_garbage(alice_bases, bob_bases, bob_measured_bits)

    # 8) Compute the true qber
    errors = int(np.sum(alice_key != bob_key))
    qber = (errors / len(alice_key)) if len(alice_key) else 0.0

    return {
        'alice_sifted_key': alice_key.astype(np.uint8),
        'bob_sifted_key': bob_key.astype(np.uint8),
        'n_bits': n_bits,
        'true_qber': float(qber),
        'misalignment_value_used': float(misalignment_std_dev),
        'depolarising_value_used': float(depolarizing_prob),
        'ge_params_used': {'p': float(p), 'r': float(r), 'k': float(k), 'h': float(h)}
    }


#########################################################################
#                                  Dataset                              #
#########################################################################
def truncate_bits(bits, length):
    if len(bits) > length:
        return bits[:length]
    if len(bits) < length:
        return np.pad(bits, (0, length - len(bits)), mode="constant")
    return bits


def _worker(args):
    (n_bits, misalign_dev, depol_p, p, r, k, h, i, sifted_key_length, seed) = args

    sample = generate_noisy_qkd_sample(
        n_bits=n_bits,
        misalignment_std_dev=misalign_dev,
        depolarizing_prob=depol_p,
        p=p, r=r, k=k, h=h,
        seed=seed,
    )

    return (
        i,
        truncate_bits(sample['alice_sifted_key'], sifted_key_length),
        truncate_bits(sample['bob_sifted_key'], sifted_key_length),
        len(sample['alice_sifted_key']),
        sample['n_bits'],
        sample['true_qber'],
        sample['misalignment_value_used'],
        sample['depolarising_value_used'],
        sample['ge_params_used'],
    )


def generate_dataset(num_samples, n_bits_range, num_threads=8, seed_base=12345, high_qber_mode=False):
    sifted_key_length = n_bits_range[1] // 2

    print("Dataset generation began")
    print(f"Num. samples: {num_samples}")
    print(f"Num. threads (processes): {num_threads}")
    print(f"Bit Range: {n_bits_range}")

    # Pre-allocate arrays
    alice_sifted_keys   = np.ndarray((num_samples, sifted_key_length), dtype=np.uint8)
    bob_sifted_keys     = np.ndarray((num_samples, sifted_key_length), dtype=np.uint8)
    sifted_lengths      = np.zeros(num_samples, dtype=np.int32)
    n_bits_collection   = np.zeros(num_samples, dtype=np.int32)
    true_qbers          = np.zeros(num_samples, dtype=np.float32)
    misalignment_values = np.zeros(num_samples, dtype=np.float32)
    depolarising_values = np.zeros(num_samples, dtype=np.float32)

    # GE params
    p_values = np.zeros(num_samples, dtype=np.float32)
    r_values = np.zeros(num_samples, dtype=np.float32)
    k_values = np.zeros(num_samples, dtype=np.float32)
    h_values = np.zeros(num_samples, dtype=np.float32)

    dataset = {
        'alice_sifted_keys': alice_sifted_keys,
        'bob_sifted_keys': bob_sifted_keys,
        'sifted_lengths': sifted_lengths,
        'n_bits_collection': n_bits_collection,
        'true_qbers': true_qbers,
        'misalignment_values': misalignment_values,
        'depolarising_values': depolarising_values,
        'p_values': p_values,
        'r_values': r_values,
        'k_values': k_values,
        'h_values': h_values,
        'sifted_truncated_length': sifted_key_length
    }

    # Build tasks
    rng = np.random.default_rng(seed_base)
    seeds = rng.integers(0, 2**31-1, size=num_samples, dtype=np.int64)

    tasks_args = []
    for i in range(num_samples):
        n_bits = int(rng.integers(n_bits_range[0], n_bits_range[1]))
        depol_p, misalign_dev = sample_depol_and_misalignment(rng)
        p, r, k, h = sample_ge_params(rng, high_qber_mode)
        tasks_args.append((n_bits, misalign_dev, depol_p, p, r, k, h, i, sifted_key_length, int(seeds[i])))

    print('Started')
    with Pool(processes=num_threads) as pool:
        for i, a_key, b_key, sift_len, n_bits, qber, misalign_dev, depol_p, ge_params in tqdm(
            pool.imap_unordered(_worker, tasks_args, chunksize=1),
            total=num_samples
        ):
            dataset['alice_sifted_keys'][i] = a_key
            dataset['bob_sifted_keys'][i]   = b_key
            dataset['sifted_lengths'][i]    = sift_len
            dataset['n_bits_collection'][i] = n_bits
            dataset['true_qbers'][i]        = qber
            dataset['misalignment_values'][i] = misalign_dev
            dataset['depolarising_values'][i] = depol_p

            dataset['p_values'][i] = ge_params['p']
            dataset['r_values'][i] = ge_params['r']
            dataset['k_values'][i] = ge_params['k']
            dataset['h_values'][i] = ge_params['h']

    print('Ended')
    return dataset

#########################################################################
#                                  Main                                 #
#########################################################################
NUM_SAMPLES  = 200000
NUM_SAMPLES_HIGH_QBER  = 300000
N_BITS_RANGE = (100, 2000)
NUM_THREADS  = 16
SRC_FOLDER = "Datasets"
if __name__ == '__main__':
    num_threads = NUM_THREADS
    if (num_threads > cpu_count()):
        num_threads = int(0.7*cpu_count())

    def generate_and_save_datasets(num_samples, high_qber_mode):
        print(f"HIGH_QBER_MODE:\t {high_qber_mode}")
        start_time = time.time()
        qkd_dataset = generate_dataset(num_samples, N_BITS_RANGE, num_threads, high_qber_mode=high_qber_mode)
        end_time = time.time()

        print("\n--- Dataset Generation Complete ---")
        print(f"Successfully generated {num_samples} samples.")
        print(f"Total execution time: {end_time - start_time:.2f} seconds")

        filename = f"qkd_dataset_GE_{num_samples}_maxbits_{N_BITS_RANGE[1]}{'_high_qber' if high_qber_mode else ''}.pkl"
        filename = os.path.join(SRC_FOLDER, filename)
        with open(filename, 'wb') as f:
            pickle.dump(qkd_dataset, f)
        print(f"Dataset successfully saved to {filename}")
        print()

    # Generate first dataset for normal/lower QBERS
    generate_and_save_datasets(NUM_SAMPLES, False)
    print()
    generate_and_save_datasets(NUM_SAMPLES_HIGH_QBER, True)