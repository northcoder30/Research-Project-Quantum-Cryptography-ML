import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def load_dataset(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)

def combineDatasets(datasets):
    _, sifted_key_length = datasets[0]['alice_sifted_keys'].shape
    # Get total number of samples
    L = 0
    for dataset in datasets:
        num_samples, _ = dataset['alice_sifted_keys'].shape
        L += num_samples
    
    # Initialise the arrays
    alice_sifted_keys   = np.ndarray((L, sifted_key_length), dtype=np.uint8)
    bob_sifted_keys     = np.ndarray((L, sifted_key_length), dtype=np.uint8)
    sifted_lengths      = np.zeros(L, dtype=np.int32)
    n_bits_collection   = np.zeros(L, dtype=np.int32)
    true_qbers          = np.zeros(L, dtype=np.float32)
    misalignment_values = np.zeros(L, dtype=np.float32)
    depolarising_values = np.zeros(L, dtype=np.float32)
    p_values = np.zeros(L, dtype=np.float32)
    r_values = np.zeros(L, dtype=np.float32)
    k_values = np.zeros(L, dtype=np.float32)
    h_values = np.zeros(L, dtype=np.float32)

    # Extend the arrays
    i = 0
    for dataset in datasets:
        num_samples = dataset['alice_sifted_keys'].shape[0]

        alice_sifted_keys[i:i+num_samples] = dataset['alice_sifted_keys']
        bob_sifted_keys[i:i+num_samples] = dataset['bob_sifted_keys']
        sifted_lengths[i:i+num_samples] = dataset['sifted_lengths']
        n_bits_collection[i:i+num_samples] = dataset['n_bits_collection']
        true_qbers[i:i+num_samples] = dataset['true_qbers']
        misalignment_values[i:i+num_samples] = dataset['misalignment_values']
        depolarising_values[i:i+num_samples] = dataset['depolarising_values']
        p_values[i:i+num_samples] = dataset['p_values']
        r_values[i:i+num_samples] = dataset['r_values']
        k_values[i:i+num_samples] = dataset['k_values']
        h_values[i:i+num_samples] = dataset['h_values']

        i += num_samples

    return {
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
        'sifted_truncated_length': datasets[0]["sifted_truncated_length"]
    }

def balance_qber_max_per_bin(dataset, n_bins=60, max_per_bin=4000, seed=42):
    rng = np.random.default_rng(seed)
    qbers = dataset["true_qbers"]
    L = len(qbers)

    # Build bins from min to max QBER present
    bin_edges = np.linspace(qbers.min(), qbers.max(), n_bins + 1)

    selected_indices = []
    for i in range(n_bins):
        # Include the right edge on the last bin to avoid dropping max value
        if i < n_bins - 1:
            bin_mask = (qbers >= bin_edges[i]) & (qbers < bin_edges[i+1])
        else:
            bin_mask = (qbers >= bin_edges[i]) & (qbers <= bin_edges[i+1])
        bin_indices = np.where(bin_mask)[0]

        if len(bin_indices) == 0:
            continue

        if len(bin_indices) > max_per_bin:
            chosen = rng.choice(bin_indices, size=max_per_bin, replace=False)
        else:
            chosen = bin_indices  # keep all if fewer than the cap

        selected_indices.append(chosen)

    if len(selected_indices) == 0:
        raise ValueError("No samples selected; check your bins or data.")

    selected_indices = np.concatenate(selected_indices)

    # Subset only array-like fields whose first dimension is L
    balanced = {}
    for k, v in dataset.items():
        if isinstance(v, np.ndarray) and v.shape[0] == L:
            balanced[k] = v[selected_indices]
        else:
            balanced[k] = v  # keep metadata/scalars unchanged

    return balanced, selected_indices, bin_edges

def plot_qber_distribution(dataset, filename, bins=50, out_path=None):
    qbers = dataset["true_qbers"]

    plt.figure(figsize=(7,5))
    plt.title(f"QBERs in {filename}", fontsize=14)
    plt.xlabel("QBER", fontsize=12)
    plt.ylabel("Number of samples", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    plt.hist(qbers, bins=bins, color="skyblue", edgecolor="black", alpha=0.7)
    plt.tight_layout()
    #plt.show()

    if out_path:
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()


SRC_FOLDER = "datasets"
SAVE_COMBINED = True
if __name__ == "__main__":
    filenames = [
        "qkd_dataset_GE_200000_maxbits_2000.pkl",
        "qkd_dataset_GE_300000_maxbits_2000_high_qber.pkl",
    ]
    filenames = [os.path.join(SRC_FOLDER, filename) for filename in filenames]
    datasets = [load_dataset(filename) for filename in filenames]

    # Plot QBER for each dataset
    for dataset in datasets:
        num_samples = dataset['alice_sifted_keys'].shape[0]
        num_samples = round(num_samples/1000)
        
        filename = os.path.join(SRC_FOLDER, f"{num_samples}k_dataset_qbers.png")
        plot_qber_distribution(dataset, f"{num_samples}k Dataset", bins=60, out_path=filename)
    
    combined_dataset = combineDatasets(datasets)
    num_samples = combined_dataset['alice_sifted_keys'].shape[0]
    print(f"Combined samples:\t {num_samples}")

    filename = os.path.join(SRC_FOLDER, f"combined_{num_samples}k_dataset_qbers.png")
    plot_qber_distribution(combined_dataset, 'Combined Dataset: 200k + 300k', bins=60, out_path=filename)

    max_per_bin = 8000
    balanced_dataset, kept_idx, bin_edges = balance_qber_max_per_bin(
        combined_dataset, n_bins=60, max_per_bin=max_per_bin, seed=42
    )

    num_samples = balanced_dataset['alice_sifted_keys'].shape[0]
    print(f"Balanced samples:\t {num_samples}")

    if SAVE_COMBINED:
        filename = os.path.join(SRC_FOLDER, f"qkd_dataset_GE_balanced.pkl")
        with open(filename, 'wb') as f:
            pickle.dump(balanced_dataset, f)
        print(f'Saved:\t {filename}')

    filename = os.path.join(SRC_FOLDER, f"balanced_dataset_qbers.png")
    plot_qber_distribution(balanced_dataset, f"Balanced Dataset", bins=60, out_path=filename)