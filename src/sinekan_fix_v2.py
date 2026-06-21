# ============================================================
# FIXED SineKAN -- replace the entire LearnableSineKANLayer /
# SineKANClassifier / train_sinekan_fair block with this version.
#
# Bug fix: phi was incorrectly shaped (in_dim, out_dim, n_freq) and
# broadcast against a 3D basis tensor -- shape mismatch. Correct
# shapes: omega is shared across (i,j) -- (n_freq,); phi varies by
# output unit and frequency only -- (out_dim, n_freq), per the
# SineKAN formulation y_j = sum_{i,k} w_ijk * sin(omega_k*x_i + phi_jk).
#
# Memory fix: a correctly-shaped basis tensor is 4D (batch, in_dim,
# out_dim, n_freq). With in_dim=1280 (raw ESM-2 width) this would be
# tens of GB. We add a linear bottleneck (1280 -> 64) BEFORE the
# SineKAN layers, exactly as proposed in the original EnzyKAN draft's
# compression-bottleneck design -- this keeps SineKAN operating on a
# small input width, which is both memory-safe and closer to the
# architecture you originally described.
# ============================================================

import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

class LearnableSineKANLayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, n_freq=6):
        super().__init__()
        self.in_dim, self.out_dim, self.n_freq = in_dim, out_dim, n_freq
        self.omega = torch.nn.Parameter(torch.rand(n_freq) * 3 + 0.1)       # (n_freq,)
        self.phi = torch.nn.Parameter(torch.zeros(out_dim, n_freq))          # (out_dim, n_freq)
        self.weight = torch.nn.Parameter(torch.randn(in_dim, out_dim, n_freq) * 0.05)
        self.bias = torch.nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        # x: (B, in_dim)
        x_exp = x.unsqueeze(-1).unsqueeze(-1)                    # (B, in_dim, 1, 1)
        omega = self.omega.view(1, 1, 1, -1)                      # (1, 1, 1, n_freq)
        phi = self.phi.view(1, 1, self.out_dim, self.n_freq)      # (1, 1, out_dim, n_freq)
        basis = torch.sin(omega * x_exp + phi)                    # (B, in_dim, out_dim, n_freq)
        out = torch.einsum('biok,iok->bo', basis, self.weight) + self.bias
        return out

class SineKANClassifier(torch.nn.Module):
    """Linear bottleneck (in_dim -> bottleneck_dim) followed by two
    learnable SineKAN layers, matching the compression-bottleneck
    design from the original EnzyKAN draft."""
    def __init__(self, in_dim, n_classes, bottleneck_dim=64, hidden_dim=32, n_freq=6):
        super().__init__()
        self.bottleneck = torch.nn.Sequential(
            torch.nn.Linear(in_dim, bottleneck_dim),
            torch.nn.GELU(),
        )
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
    loss matches class_weight='balanced' used by the other models."""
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

# ============================================================
# Usage inside your CV loop is unchanged:
#   skan = train_sinekan_fair(Xtr_s, ytr, n_classes=len(classes_sorted), device=device)
#   with torch.no_grad():
#       p = skan(torch.tensor(Xte_s, dtype=torch.float32).to(device)).argmax(1).cpu().numpy()
#   results["sinekan_learnable"].append(f1_score(yte, p, average='macro'))
#   acc_results["sinekan_learnable"].append(accuracy_score(yte, p))
# ============================================================
