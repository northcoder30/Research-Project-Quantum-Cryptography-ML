import os, pickle, random
from typing import Tuple

import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK']='True'

def set_seed(seed: int):
    random.seed(seed); 
    np.random.seed(seed); 
    torch.manual_seed(seed)

def ensure_dir(p): 
    os.makedirs(p, exist_ok=True)

######################################################################################
#                                Models and Dataloader                               #
######################################################################################
class QBERDataset(Dataset):
    def __init__(self, Alice_sifted_keys: np.ndarray, Bob_sifted_keys: np.ndarray, True_sifted_lengths: np.ndarray, True_qbers: np.ndarray):
        self.Alice_sifted_keys = Alice_sifted_keys
        self.Bob_sifted_keys = Bob_sifted_keys
        self.True_sifted_lengths = True_sifted_lengths.astype(np.int32)
        self.True_qbers = True_qbers.astype(np.float32)
        self.Padded_length = Alice_sifted_keys.shape[1] # Padded length of the bits

    def __len__(self):
        return self.Alice_sifted_keys.shape[0]

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, ...]:
        # Get the raw sifted keys for both alice bob
        alice_key = self.Alice_sifted_keys[i]
        bob_key = self.Bob_sifted_keys[i]

        # Map both keys from (0,1) -> (-1,1) so we can multiply both keys without it being 0.
        alice_mapped_key = (2.0 * alice_key.astype(np.float32) - 1.0)
        bob_mapped_key = (2.0 * bob_key.astype(np.float32) - 1.0)

        # Build masks for alice and bob, so we now what are the actual bits vs passed bits.
        # This is in prep for the model, as itll allow us to only apply loss for the actual bits and not the padded stuff
        true_sifted_length = int(self.True_sifted_lengths[i])
        # Mask for alice
        alice_masks = np.zeros(self.Padded_length, dtype=np.float32)
        alice_masks[:true_sifted_length] = 1.0
        # Mask for bob
        bob_masks = np.zeros(self.Padded_length, dtype=np.float32)
        bob_masks[:true_sifted_length] = 1.0

        return (
            torch.from_numpy(alice_mapped_key), 
            torch.from_numpy(alice_masks),
            torch.from_numpy(bob_mapped_key), 
            torch.from_numpy(bob_masks),
            torch.tensor(self.True_qbers[i], dtype=torch.float32) # true qber
        )

# Model
class Encoder(nn.Module):
    def __init__(self, in_len: int, latent_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_len, 512), nn.Hardswish(),
            nn.Linear(512, 256),    nn.Hardswish(),
            nn.Linear(256, 128),    nn.Hardswish(),
            nn.Linear(128, latent_dim)
        )
    def forward(self, x, x_mask):
        # mask out padded positions
        masked = x * x_mask
        return self.net(masked)

class QBERHead(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        in_dim = 4 * latent_dim # This will store 3 feature vectors based operations on Alice/Bob latent vector
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Hardswish(),
            nn.Linear(128, 64),     nn.Hardswish(),
            nn.Linear(64, 16),     nn.Hardswish(),
            nn.Linear(16, 1),
        )
        self.ratio_a = nn.Parameter(torch.tensor(0.5))
        self.ratio_b  = nn.Parameter(torch.tensor(0.5))
    def forward(self, Za, Zb):
        diff = Za - Zb
        summ = self.ratio_a*Za + self.ratio_b*Zb
        feats = torch.cat([diff.abs(), summ, Za * Zb, diff.pow(2)], dim=-1)
        logits = self.net(feats).squeeze(-1)
        
        qber_pred   = 1 * torch.sigmoid(logits)        # capped at 50% since the training data doesnt really contain 0.5 error sample
        #qber_pred = nn.Softsign()(logits)  # maps to [0,1]
        #qber_pred = torch.clamp(qber_pred, 0.0, 0.5)  # clip, not squash

        return qber_pred

class SiameseQBER(nn.Module):
    def __init__(self, in_len: int, latent_dim: int):
        super().__init__()
        self.Encoder = Encoder(in_len, latent_dim)
        self.QBERHead = QBERHead(latent_dim)
        
        # Weights to map latent distance to QBER
        self.latent_dist_loss_weight  = 0.15            # Secondary loss weight
        self.alpha = nn.Parameter(torch.tensor(1.0))    # Scale amount
        self.beta  = nn.Parameter(torch.tensor(0.0))    # Shift amount

    def forward(self, alice_key, alice_mask, bob_key, bob_mask, true_qber=None):
        Za, Zb = self.Encoder(alice_key, alice_mask), self.Encoder(bob_key, bob_mask)
        qber_pred = self.QBERHead(Za, Zb)
        loss = None
        if true_qber is not None:
            # Main loss is between the qbers
            loss = F.huber_loss(qber_pred, true_qber)
            # Secondary loss to "force" the distance between latent vectors to represent QBER. 
            diff = Za - Zb
            dist_hat = self.alpha * diff.norm(dim=-1) + self.beta
            loss += self.latent_dist_loss_weight * F.mse_loss(dist_hat, true_qber)

        return qber_pred, loss

######################################################################################
#                                      Methods                                       #
######################################################################################
def train_model(train_ds, val_ds, in_len, batch_size, epochs, lr, latent_dim, device):
    model = SiameseQBER(in_len, latent_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    train_losses, val_losses = [], []
    for ep in range(1, epochs + 1):
        tot_loss = 0.0; 
        num_samples = 0
        model.train(); 
        for alice_key, alice_mask, bob_key, bob_mask, true_qber in tqdm(train_loader):
            # Use correct device
            alice_key, alice_mask = alice_key.to(device), alice_mask.to(device)
            bob_key, bob_mask = bob_key.to(device), bob_mask.to(device)
            true_qber = true_qber.to(device)

            opt.zero_grad()
            _, loss = model(alice_key, alice_mask, bob_key, bob_mask, true_qber)
            loss.backward(); 
            opt.step()

            # Store the total loss and samples so we can mean it
            current_batch_size = alice_key.size(0); 
            tot_loss += loss.item() * current_batch_size; 
            num_samples += current_batch_size
        
        # Average loss
        train_losses.append(tot_loss/num_samples)

        val_tot_loss = 0.0; 
        val_num_samples = 0
        model.eval(); 
        with torch.no_grad():
            for alice_key, alice_mask, bob_key, bob_mask, true_qber in val_loader:
                # Use correct device
                alice_key, alice_mask = alice_key.to(device), alice_mask.to(device)
                bob_key, bob_mask = bob_key.to(device), bob_mask.to(device)
                true_qber = true_qber.to(device)

                _, vloss = model(alice_key, alice_mask, bob_key, bob_mask, true_qber)
                # Store the total loss and samples so we can mean it
                current_batch_size = alice_key.size(0); 
                val_tot_loss += vloss.item() * current_batch_size; 
                val_num_samples += current_batch_size
        val_losses.append(val_tot_loss/val_num_samples)

        print(f"[E{ep:02d}] train={train_losses[-1]:.7f}  val={val_losses[-1]:.7f}")

    return model, train_losses, val_losses

def evaluate(model, test_ds, device):
    loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    pred_qbers, true_qbers = [], []
    model.eval()
    with torch.no_grad():
        for alice_key, alice_mask, bob_key, bob_mask, true_qber in loader:
            # Use correct device
            alice_key, alice_mask = alice_key.to(device), alice_mask.to(device)
            bob_key, bob_mask = bob_key.to(device), bob_mask.to(device)

            # Set tru_qber to None
            qber_pred, _ = model(alice_key, alice_mask, bob_key, bob_mask, true_qber=None)

            pred_qbers.append(qber_pred.cpu().numpy())
            true_qbers.append(true_qber.numpy())
    pred_qbers = np.concatenate(pred_qbers, axis=0)
    true_qbers = np.concatenate(true_qbers, axis=0)

    # Calculate metrics
    mae  = float(np.mean(np.abs(pred_qbers - true_qbers)))          # Mean absolute error
    rmse = float(np.sqrt(np.mean((pred_qbers - true_qbers) ** 2)))  # Root mean squared error
    rho, _ = spearmanr(pred_qbers, true_qbers)                      # Spearmans rank

    return pred_qbers, true_qbers, (mae, rmse, rho)


######################################################################################
#                                     Plotting                                       #
######################################################################################
def save_loss_plot(train_losses, val_losses, out_path):
    plt.figure()
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch"); 
    plt.ylabel("Combined Loss (Huber + λ·MSE)")

    plt.plot(range(1, len(train_losses)+1), train_losses, label="train")
    plt.plot(range(1, len(val_losses)+1),   val_losses,   label="val")

    plt.legend(); 
    plt.savefig(out_path, bbox_inches="tight"); 
    plt.close()

def save_scatter_plot(x, y, title, out_path):
    plt.figure()
    plt.title(title)
    plt.xlabel("True QBER")
    plt.ylabel("Predicted QBER")

    plt.scatter(x, y, s=9)

    lo = float(min(min(x), min(y))); 
    hi = float(max(max(x), max(y)))
    xs = np.linspace(lo, hi, 200)
    plt.plot(xs, xs, linestyle="--")

    plt.savefig(out_path, bbox_inches="tight"); 
    plt.close()

def sampling_baseline_qbers(test_subset, Alice_keys, Bob_keys, True_sifted_lengths,
                            sample_size, repeats, seed):
    rng = np.random.default_rng(seed)
    idxs = np.array(test_subset.indices, dtype=int)

    sampled_qbers = []
    true_qbers_for_plots = []
    for rep in range(repeats):
        for i in idxs:
            # Only compare the true sifted length part
            sifted_length = min(int(True_sifted_lengths[i]), Alice_keys.shape[1]) 
            alice_key = Alice_keys[i, :sifted_length]
            bob_key = Bob_keys[i, :sifted_length]

            # Randomly sample some indicies
            actual_sample_size = min(sample_size, sifted_length)
            indicies = rng.choice(sifted_length, size=actual_sample_size)

            qber_est = float(np.mean(alice_key[indicies] != bob_key[indicies]))
            sampled_qbers.append(qber_est)
            # use the *true* QBER label you’re plotting against (you already use True_qbers)
            true_qbers_for_plots.append(float(True_qbers[i]))

    return np.array(true_qbers_for_plots, dtype=float), np.array(sampled_qbers, dtype=float)

def save_model_vs_random_sampling_scatter(true_ml, pred_ml, true_samp, pred_samp, m_bits, out_path: str):
    plt.figure()
    plt.title("Model vs Random 64-bit Sampling")
    plt.xlabel("True QBER")
    plt.ylabel("Estimated QBER")

    # Plot qber from model and qber from random sampling
    plt.scatter(true_samp, pred_samp, s=8, alpha=0.35, c="C1", label=f"Random {m_bits}-bit samples")
    plt.scatter(true_ml,   pred_ml,   s=8, alpha=0.35, c="C2", label="ML predictions")

    X_LIMIT = 0.35
    # Plot y=x as a reference.
    plt.plot([0, X_LIMIT], [0, X_LIMIT], linestyle="--")
    plt.xlim(left=0, right=X_LIMIT)

    plt.legend()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

######################################################################################
#                                     Configs                                        #
######################################################################################
SRC_FOLDER = "datasets"
OUT_FOLDER = "outputs"
DATASET_FILENAME ="qkd_dataset_GE_balanced.pkl"
PICKLE_PATH = os.path.join(SRC_FOLDER, DATASET_FILENAME)
BATCH_SIZE      = 128
EPOCHS          = 15
LEARNING_RATE   = 5e-4
LATENT_DIM      = 64
VAL_SPLIT       = 0.10           # fraction of (non-test) for validation
TEST_SPLIT      = 0.10           # fraction for test
RANDOM_SEED     = 123
DATASET_LIMIT   = None
SKIP_TRAINING   = False

# Random sampling
SAMPLE_M = LATENT_DIM
SAMPLE_REPEATS = 12
BASELINE_SEED = 2025

######################################################################################
#                                       Main                                         #
######################################################################################
print('-'*65)
set_seed(RANDOM_SEED)

# Load dataset
with open(PICKLE_PATH, "rb") as f:
    dataset = pickle.load(f)
DATASET_LIMIT = DATASET_LIMIT or len(dataset["alice_sifted_keys"])

Alice_sifted_keys = dataset["alice_sifted_keys"][:DATASET_LIMIT]
Bob_sifted_keys = dataset["bob_sifted_keys"][:DATASET_LIMIT]
True_sifted_lengths = dataset["sifted_lengths"][:DATASET_LIMIT]
True_qbers = dataset["true_qbers"][:DATASET_LIMIT]

N, L = Alice_sifted_keys.shape
print(f"Loaded dataset:\t Samples={N}\t SiftedLength={L}")

full_dataset = QBERDataset(Alice_sifted_keys, Bob_sifted_keys, True_sifted_lengths, True_qbers)

# Split into train/val/test
n_total = len(full_dataset)
n_test = int(TEST_SPLIT * n_total)
n_val  = int(VAL_SPLIT  * (n_total - n_test))
n_train = n_total - n_val - n_test
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, 
    [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)
print(f"Dataset splits:\t train: {len(train_dataset)}\t val: {len(val_dataset)}\t test: {len(test_dataset)}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device:\t\t {DEVICE}")
if not SKIP_TRAINING:
    print('-'*65)
    print(f"Started training for {EPOCHS} epochs")
    # Train the model
    model, train_losses, val_losses = train_model(
        train_dataset, 
        val_dataset, 
        in_len=L, 
        batch_size=BATCH_SIZE, 
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        latent_dim=LATENT_DIM,
        device=DEVICE
    )
    # Evaluate on the test dataset
    preds, trues, metrics = evaluate(model, test_dataset, device=DEVICE)
    print('-'*65)
    print(f"Metrics:\t MAE={metrics[0]:.4f}\t RMSE={metrics[1]:.4f}\t Spearman={metrics[2]:.4f}")
    print('-'*65)

    ensure_dir(OUT_FOLDER)
    filename = os.path.join(OUT_FOLDER, f"qber_model_{EPOCHS}.pt")
    torch.save({
        "state_dict": model.state_dict(), 
        "in_len": L, 
        "latent_dim": LATENT_DIM
        }, 
        filename
    )
    print(f"Saved model:\t {filename}")
    print()

    # Plot loss over epochs
    filename = os.path.join(OUT_FOLDER, "training_losses.png")
    save_loss_plot(train_losses, val_losses, filename)
    print(f"Saved:\t {filename}")

    # Plot estimated qber against true qber scatter
    filename = os.path.join(OUT_FOLDER, "predicted_vs_true_qber.png")
    save_scatter_plot(list(trues), list(preds), "Predicted vs TRUE QBER (Test)", filename)
    print(f"Saved:\t {filename}")
else:
    # Load the saved model checkpoint
    filename = os.path.join(OUT_FOLDER, f"qber_model_{EPOCHS}.pt")
    ckpt = torch.load(filename, map_location="cpu")
    model = SiameseQBER(
        in_len=ckpt["in_len"],
        latent_dim=ckpt["latent_dim"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded model:\t {filename}")

    # Evaluate on the test dataset
    preds, trues, metrics = evaluate(model, test_dataset, device=DEVICE)
    print('-'*65)
    print(f"Metrics:\t MAE={metrics[0]:.4f}\t RMSE={metrics[1]:.4f}\t Spearman={metrics[2]:.4f}")
    print('-'*65)
# Plot the comparison against if sampling randomly 
# --- Random-sampling baseline: how "thick" is a classical 64-bit estimator? ---
overlay_png = os.path.join(OUT_FOLDER, f"model_vs_random_sample{LATENT_DIM}.png")

true_samp, pred_samp = sampling_baseline_qbers(
    test_dataset, 
    Alice_keys=Alice_sifted_keys, 
    Bob_keys=Bob_sifted_keys, 
    True_sifted_lengths=True_sifted_lengths,
    sample_size=SAMPLE_M, repeats=SAMPLE_REPEATS, seed=BASELINE_SEED
)

save_model_vs_random_sampling_scatter(trues, preds, true_samp, pred_samp, SAMPLE_M, overlay_png)
print(f"Saved:\t {overlay_png}")