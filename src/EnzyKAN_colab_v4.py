# ============================================================
# EnzyKAN-Lite v4 -- Colab, targeting higher accuracy
# Changes from v3:
#   1. esm2_t33_650M_UR50D instead of esm2_t12_35M (1280-dim vs 480-dim
#      embeddings -- this is the single biggest lever for accuracy).
#   2. Full dataset (no 400/class subsampling).
#   3. Fixed SineKAN training (no test-fold leakage, class-weighted,
#      longer training -- see sinekan_fix.py).
# Needs a Colab GPU with >=16GB VRAM for the 650M model on full data
# (A100 if available; T4 will work but slower -- reduce BATCH if you
# hit out-of-memory).
# ============================================================

!pip install -q fair-esm scikit-learn pandas torch --upgrade

import torch, esm, numpy as np, pandas as pd, urllib.request, time
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ---- SineKAN (learnable, fair: validation split carved from TRAIN only) ----
class LearnableSineKANLayer(torch.nn.Module):
    """y_j = sum_{i,k} w_ijk * sin(omega_k * x_i + phi_jk).
    omega shared across (i,j) -> (n_freq,); phi varies by output unit
    and frequency only -> (out_dim, n_freq); weight -> (in_dim, out_dim, n_freq)."""
    def __init__(self, in_dim, out_dim, n_freq=6):
        super().__init__()
        self.in_dim, self.out_dim, self.n_freq = in_dim, out_dim, n_freq
        self.omega = torch.nn.Parameter(torch.rand(n_freq) * 3 + 0.1)
        self.phi = torch.nn.Parameter(torch.zeros(out_dim, n_freq))
        self.weight = torch.nn.Parameter(torch.randn(in_dim, out_dim, n_freq) * 0.05)
        self.bias = torch.nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        x_exp = x.unsqueeze(-1).unsqueeze(-1)                     # (B, in_dim, 1, 1)
        omega = self.omega.view(1, 1, 1, -1)                       # (1, 1, 1, n_freq)
        phi = self.phi.view(1, 1, self.out_dim, self.n_freq)       # (1, 1, out_dim, n_freq)
        basis = torch.sin(omega * x_exp + phi)                     # (B, in_dim, out_dim, n_freq)
        return torch.einsum('biok,iok->bo', basis, self.weight) + self.bias

class SineKANClassifier(torch.nn.Module):
    """Linear bottleneck (in_dim -> bottleneck_dim) before the SineKAN
    layers -- matches the compression-bottleneck design from the original
    EnzyKAN draft, and keeps the 4D basis tensor a manageable size given
    the 1280-dim ESM-2 input (without it, basis would be tens of GB)."""
    def __init__(self, in_dim, n_classes, bottleneck_dim=64, hidden_dim=32, n_freq=6):
        super().__init__()
        self.bottleneck = torch.nn.Sequential(
            torch.nn.Linear(in_dim, bottleneck_dim), torch.nn.GELU())
        self.l1 = LearnableSineKANLayer(bottleneck_dim, hidden_dim, n_freq)
        self.drop = torch.nn.Dropout(0.2)
        self.l2 = LearnableSineKANLayer(hidden_dim, n_classes, n_freq)

    def forward(self, x):
        z = self.bottleneck(x)
        h = torch.tanh(self.l1(z))
        h = self.drop(h)
        return self.l2(h)

def train_sinekan_fair(X_train, y_train, n_classes, device,
                        epochs=300, lr=2e-3, bottleneck_dim=64, hidden_dim=32,
                        n_freq=6, patience=30):
    """Validation split carved from TRAINING data only -- never touches the
    test fold, so the comparison to LogReg/MLP/HGB is fair. Class-weighted
    loss matches the class_weight='balanced' used by the other models."""
    Xtr, Xval, ytr, yval = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=0
    )
    classes, counts = np.unique(ytr, return_counts=True)
    class_w = torch.tensor(len(ytr) / (len(classes) * counts), dtype=torch.float32).to(device)

    model = SineKANClassifier(X_train.shape[1], n_classes, bottleneck_dim, hidden_dim, n_freq).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32).to(device)
    ytr_t = torch.tensor(ytr, dtype=torch.long).to(device)
    Xval_t = torch.tensor(Xval, dtype=torch.float32).to(device)

    best_f1, best_state, no_improve = -1, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(Xtr_t)
        loss = torch.nn.functional.cross_entropy(out, ytr_t, weight=class_w)
        loss.backward()
        opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xval_t).argmax(1).cpu().numpy()
        f1 = f1_score(yval, pred, average='macro')
        if f1 > best_f1:
            best_f1, best_state, no_improve = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    model.load_state_dict(best_state)
    return model

# ---- 1. Full real dataset ----
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/tttianhao/CLEAN/main/app/data/split30.csv", "split30.csv")
df = pd.read_csv("split30.csv", sep="\t")
df["ec_main"] = df["EC"].apply(lambda x: int(str(x).split(";")[0].split(",")[0].split(".")[0]))
df = df[df["Sequences"].str.len().between(20, 1000)].reset_index(drop=True)
print(f"Full dataset: {len(df)} sequences")
print(df["ec_main"].value_counts().sort_index())

# ---- 2. Bigger ESM-2 model ----
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model = model.to(device).eval()
if device == "cuda":
    model = model.half()  # fp16 to fit on smaller GPUs / go faster
batch_converter = alphabet.get_batch_converter()

@torch.no_grad()
def embed_batch(seqs):
    data = [(str(i), s) for i, s in enumerate(seqs)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)
    out = model(tokens, repr_layers=[33])
    reps = out["representations"][33].float()
    return np.array([reps[i, 1:len(s) + 1].mean(0).cpu().numpy() for i, s in enumerate(seqs)])

print("Computing ESM-2 (650M) embeddings -- this will take a while on the full dataset...")
BATCH = 4  # reduce to 2 if you hit OOM
seqs = df["Sequences"].tolist()
all_emb = []
t0 = time.time()
for i in range(0, len(seqs), BATCH):
    all_emb.append(embed_batch(seqs[i:i + BATCH]))
    if i % 200 == 0:
        print(f"  {i}/{len(seqs)}  ({time.time()-t0:.0f}s elapsed)")
X = np.vstack(all_emb)
y = df["ec_main"].values
np.save("esm2_650M_embeddings.npy", X)
np.save("labels.npy", y)
print("Embedding matrix:", X.shape, " saved to disk.")

# ---- 3. Classifiers (5-fold CV) ----
classes_sorted = sorted(set(y))
label_map = {c: i for i, c in enumerate(classes_sorted)}
y_mapped = np.array([label_map[v] for v in y])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {"logreg": [], "mlp": [], "hgb": [], "sinekan_learnable": []}
acc_results = {"logreg": [], "mlp": [], "hgb": [], "sinekan_learnable": []}

for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y_mapped)):
    Xtr, Xte = X[tr_idx], X[te_idx]
    ytr, yte = y_mapped[tr_idx], y_mapped[te_idx]
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    lr = LogisticRegression(max_iter=4000, C=1.0, class_weight='balanced').fit(Xtr_s, ytr)
    p = lr.predict(Xte_s)
    results["logreg"].append(f1_score(yte, p, average='macro'))
    acc_results["logreg"].append(accuracy_score(yte, p))

    mlp = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=3000,
                         early_stopping=True, n_iter_no_change=20, alpha=1e-4).fit(Xtr_s, ytr)
    p = mlp.predict(Xte_s)
    results["mlp"].append(f1_score(yte, p, average='macro'))
    acc_results["mlp"].append(accuracy_score(yte, p))

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08)
    sw = compute_sample_weight('balanced', ytr)
    hgb.fit(Xtr_s, ytr, sample_weight=sw)
    p = hgb.predict(Xte_s)
    results["hgb"].append(f1_score(yte, p, average='macro'))
    acc_results["hgb"].append(accuracy_score(yte, p))

    skan = train_sinekan_fair(Xtr_s, ytr, n_classes=len(classes_sorted), device=device)
    with torch.no_grad():
        p = skan(torch.tensor(Xte_s, dtype=torch.float32).to(device)).argmax(1).cpu().numpy()
    results["sinekan_learnable"].append(f1_score(yte, p, average='macro'))
    acc_results["sinekan_learnable"].append(accuracy_score(yte, p))

    print(f"Fold {fold}: LogReg acc={acc_results['logreg'][-1]:.3f} f1={results['logreg'][-1]:.3f} | "
          f"MLP acc={acc_results['mlp'][-1]:.3f} f1={results['mlp'][-1]:.3f} | "
          f"HGB acc={acc_results['hgb'][-1]:.3f} f1={results['hgb'][-1]:.3f} | "
          f"SineKAN acc={acc_results['sinekan_learnable'][-1]:.3f} f1={results['sinekan_learnable'][-1]:.3f}")

print("\n===== 5-FOLD CV RESULTS (mean +/- std) =====")
for name in results:
    print(f"{name}: macro-F1={np.mean(results[name]):.3f}+/-{np.std(results[name]):.3f}  "
          f"accuracy={np.mean(acc_results[name]):.3f}+/-{np.std(acc_results[name]):.3f}")
