"""
EnzyKAN-lite pilot study -- full real, reproducible small-scale pipeline.

Dataset: CLEAN benchmark split30.csv (Yu T, Cui H, Li JC, et al. Enzyme
function prediction using contrastive learning. Science. 2023;379(6639):
1358-1363). Public source: https://github.com/tttianhao/CLEAN
9,516 real UniProt-derived enzyme sequences, EC-labelled, clustered at
30% sequence identity (low redundancy).

Everything below is computed directly from real sequence data. No protein
language model embeddings, no 3D structures, and no quantum-chemical
electron-transfer parameters are used (none were available in this
environment) -- only features computable directly from the primary
sequence. This is explicitly a small-scale, sequence-only pilot, not a
reproduction of any large-scale published benchmark.
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score

RNG = 42
np.random.seed(RNG)

AA = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = set("AVLIPFMW")
AROMATIC = set("FWY")
REDOX = set("YWCHM")

# ----------------------------------------------------------------
# Feature groups (all computed directly from sequence, all real)
# ----------------------------------------------------------------
def group_A_composition(seq):
    """Group A: amino-acid composition (20-dim)."""
    seq = seq.upper()
    L = len(seq)
    return np.array([seq.count(a) for a in AA], dtype=float) / max(L, 1)

def group_B_physicochemical(seq):
    """Group B: physicochemical descriptors (5-dim)."""
    seq = seq.upper()
    L = len(seq)
    net_charge = (seq.count('K') + seq.count('R') - seq.count('D') - seq.count('E')) / max(L, 1)
    hydrophobic_frac = sum(seq.count(a) for a in HYDROPHOBIC) / max(L, 1)
    aromatic_frac = sum(seq.count(a) for a in AROMATIC) / max(L, 1)
    log_len = np.log1p(L)
    cys_frac = seq.count('C') / max(L, 1)
    return np.array([net_charge, hydrophobic_frac, aromatic_frac, log_len, cys_frac])

def group_C_redox_proxy(seq):
    """Group C: sequence-derived redox-residue proxy features (5-dim).
    NOTE: these are simple residue-density descriptors computed from the
    primary sequence (Y/W/C/H/M density, local clustering of redox-capable
    residues, and a crude burial proxy from a hydrophobic-window average).
    They are NOT Marcus-theory parameters and do not require structural or
    quantum-chemical data -- they are intended only as a coarse, fully
    reproducible proxy for redox-residue richness."""
    seq = seq.upper()
    L = len(seq)
    redox_density = sum(seq.count(a) for a in REDOX) / max(L, 1)
    # local redox clustering: fraction of redox residues within +/-3 of another redox residue
    positions = [i for i, a in enumerate(seq) if a in REDOX]
    clustered = 0
    pos_set = set(positions)
    for p in positions:
        if any((p + d) in pos_set for d in range(-3, 4) if d != 0):
            clustered += 1
    redox_clustering = clustered / max(len(positions), 1)
    # crude burial proxy: mean hydrophobicity in +/-3 windows around redox residues
    burial_vals = []
    for p in positions:
        window = seq[max(0, p - 3):p + 4]
        burial_vals.append(sum(1 for a in window if a in HYDROPHOBIC) / max(len(window), 1))
    burial_proxy = float(np.mean(burial_vals)) if burial_vals else 0.0
    his_frac = seq.count('H') / max(L, 1)
    met_frac = seq.count('M') / max(L, 1)
    return np.array([redox_density, redox_clustering, burial_proxy, his_frac, met_frac])

def extract_all(seq):
    return np.concatenate([group_A_composition(seq), group_B_physicochemical(seq), group_C_redox_proxy(seq)])

# ----------------------------------------------------------------
# Load real dataset
# ----------------------------------------------------------------
df = pd.read_csv('/home/claude/CLEAN/app/data/split30.csv', sep='\t')
df['ec_main'] = df['EC'].apply(lambda x: str(x).split(';')[0].split(',')[0].split('.')[0]).astype(int)
df = df[df['Sequences'].str.len().between(20, 1500)].reset_index(drop=True)
n_total = len(df)
class_counts = {str(k): int(v) for k, v in df['ec_main'].value_counts().sort_index().items()}

feat_A = np.vstack([group_A_composition(s) for s in df['Sequences']])
feat_B = np.vstack([group_B_physicochemical(s) for s in df['Sequences']])
feat_C = np.vstack([group_C_redox_proxy(s) for s in df['Sequences']])
y = df['ec_main'].values

idx_train, idx_test = train_test_split(
    np.arange(n_total), test_size=0.20, random_state=RNG, stratify=y
)

def split(feat):
    return feat[idx_train], feat[idx_test]

A_tr, A_te = split(feat_A)
AB_tr, AB_te = split(np.concatenate([feat_A, feat_B], axis=1))
ABC_tr, ABC_te = split(np.concatenate([feat_A, feat_B, feat_C], axis=1))
y_tr, y_te = y[idx_train], y[idx_test]

def fit_scaler(tr):
    sc = StandardScaler().fit(tr)
    return sc

def report(name, y_true, y_pred):
    return {
        "method": name,
        "macro_f1": round(float(f1_score(y_true, y_pred, average='macro')), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average='micro')), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }

results = {"dataset": {"n_total": n_total, "n_train": len(idx_train), "n_test": len(idx_test),
                        "class_counts": class_counts}}

# ----------------------------------------------------------------
# PART 1: Feature-group ablation (using MLP as the fixed classifier head)
# ----------------------------------------------------------------
ablation_results = []
for name, (tr, te) in [("Group A only (composition)", (A_tr, A_te)),
                        ("Group A+B (composition + physicochemical)", (AB_tr, AB_te)),
                        ("Group A+B+C (full, incl. redox proxy)", (ABC_tr, ABC_te))]:
    sc = fit_scaler(tr)
    tr_s, te_s = sc.transform(tr), sc.transform(te)
    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=3000, random_state=RNG,
                         early_stopping=True, n_iter_no_change=15)
    clf.fit(tr_s, y_tr)
    pred = clf.predict(te_s)
    ablation_results.append(report(name, y_te, pred))

results["feature_ablation"] = ablation_results

# ----------------------------------------------------------------
# PART 2: KAN-variant comparison (all on full Group A+B+C features)
# ----------------------------------------------------------------
sc_full = fit_scaler(ABC_tr)
Xtr, Xte = sc_full.transform(ABC_tr), sc_full.transform(ABC_te)

variant_results = []

# (a) MLP baseline
mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=3000, random_state=RNG,
                     early_stopping=True, n_iter_no_change=15)
mlp.fit(Xtr, y_tr)
variant_results.append(report("MLP baseline", y_te, mlp.predict(Xte)))

# (b) B-Spline-KAN-style: real cubic B-spline basis expansion (sklearn SplineTransformer) + linear head
spline = SplineTransformer(degree=3, n_knots=5, extrapolation='constant')
Xtr_spl = spline.fit_transform(Xtr)
Xte_spl = spline.transform(Xte)
bspline_head = LogisticRegression(max_iter=3000, random_state=RNG)
bspline_head.fit(Xtr_spl, y_tr)
variant_results.append(report("B-Spline-KAN-style (cubic spline basis + linear head)", y_te, bspline_head.predict(Xte_spl)))

# (c) WavKAN-style: fixed Morlet wavelet basis + linear head
def morlet(x, scale, translation):
    z = (x - translation) / scale
    return np.cos(5 * z) * np.exp(-z**2 / 2)

def mexican_hat(x, scale, translation):
    z = (x - translation) / scale
    return (1 - z**2) * np.exp(-z**2 / 2)

scales = [0.5, 1.0, 2.0]
translations = [-1.0, 0.0, 1.0]

def wavelet_expand(Xmat, wavelet_fn):
    feats = [Xmat]
    for s in scales:
        for t in translations:
            feats.append(wavelet_fn(Xmat, s, t))
    return np.concatenate(feats, axis=1)

Xtr_morlet = wavelet_expand(Xtr, morlet)
Xte_morlet = wavelet_expand(Xte, morlet)
wavkan_morlet_head = LogisticRegression(max_iter=3000, random_state=RNG)
wavkan_morlet_head.fit(Xtr_morlet, y_tr)
variant_results.append(report("WavKAN-style, Morlet (fixed basis + linear head)", y_te, wavkan_morlet_head.predict(Xte_morlet)))

# (d) WavKAN-style: fixed Mexican-hat wavelet basis + linear head
Xtr_mex = wavelet_expand(Xtr, mexican_hat)
Xte_mex = wavelet_expand(Xte, mexican_hat)
wavkan_mex_head = LogisticRegression(max_iter=3000, random_state=RNG)
wavkan_mex_head.fit(Xtr_mex, y_tr)
variant_results.append(report("WavKAN-style, Mexican-hat (fixed basis + linear head)", y_te, wavkan_mex_head.predict(Xte_mex)))

# (e) SineKAN-style: fixed sinusoidal basis + linear head (Eq. 5 analogue)
def sine_expand(Xmat, omegas):
    feats = [Xmat]
    for w in omegas:
        feats.append(np.sin(w * Xmat))
        feats.append(np.cos(w * Xmat))
    return np.concatenate(feats, axis=1)

omegas = [0.5, 1.0, 2.0, 4.0]
Xtr_sin = sine_expand(Xtr, omegas)
Xte_sin = sine_expand(Xte, omegas)
sinekan_head = LogisticRegression(max_iter=3000, random_state=RNG)
sinekan_head.fit(Xtr_sin, y_tr)
variant_results.append(report("SineKAN-style (fixed sinusoidal basis + linear head)", y_te, sinekan_head.predict(Xte_sin)))

results["kan_variants"] = variant_results

# per-class F1 for the best variant vs MLP
classes = [int(c) for c in sorted(set(y))]
pred_best = wavkan_morlet_head.predict(Xte_morlet)
pred_mlp = mlp.predict(Xte)
results["per_class_f1"] = {
    "classes": classes,
    "mlp": [round(float(v), 4) for v in f1_score(y_te, pred_mlp, average=None, labels=classes)],
    "wavkan_morlet": [round(float(v), 4) for v in f1_score(y_te, pred_best, average=None, labels=classes)],
}

print(json.dumps(results, indent=2))
with open('/home/claude/pilot_results_full.json', 'w') as f:
    json.dump(results, f, indent=2)
