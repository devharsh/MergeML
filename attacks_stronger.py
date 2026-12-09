"""
Stronger adversaries against the exposed interfaces (reviewer item RP-15).

R2 asked whether the reported duality survives attackers stronger than the
linear and ridge probes of the main evaluation, naming optimization-based
inversion and membership inference specifically. This script answers both on
exactly the interfaces the two architectures share:

  splitml_h1      the common input-side representation a1 = ReLU(W1 x + b1)
  mergeml_logits  the decision-side logits z3

Three attacks, all key-free and all operating only on what the federation
actually publishes:

  A. Optimization-based feature inversion. Rather than a single probe, learn a
     full inversion map g: interface -> raw input vector by gradient descent on
     reconstruction error, then report per-feature R^2 on held-out records. This
     is the practical form of the model-inversion attack: the adversary is not
     limited to one attribute and is free to spend capacity.

  B. Sensitive-attribute inversion. The same decoder restricted to the protected
     attribute, reported as AUC so it is directly comparable to the linear and
     MLP probes already in the paper.

  C. Membership inference. Yeom-style loss thresholding plus a stronger
     learned attack on (loss, max-confidence, margin) features, AUC of deciding
     whether a record was in a client's training partition.

All attacks reuse experiment.py's data pipeline, partitions and trained models,
so the interfaces are bit-identical to those in the main results. Seeds fixed.
Nothing is hard-coded; every number is written to results/attacks_stronger.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment import (load_german, dirichlet_partition, train_federated,
                        forward, softmax, SEEDS, K, ALPHA, RESULTS)

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.preprocessing import StandardScaler


def interfaces(models, Xte):
    """The vectors each architecture actually publishes."""
    z1, a1, z2, a2, z3 = forward(models[0], Xte)
    return {"splitml_h1": a1, "mergeml_logits": z3}


# ---------------------------------------------------------------------------
# A + B. Optimization-based inversion
# ---------------------------------------------------------------------------

def inversion_attack(V, X, sens, seed):
    """Learn interface -> raw input. Returns (mean per-feature R^2 on held-out
    records, AUC of recovering the sensitive attribute from the reconstruction).

    The decoder is a two-hidden-layer MLP trained to minimise reconstruction
    error, which is the learned-inverse form of model inversion. Capacity is
    deliberately generous relative to the interface width so the attack is not
    limited by the adversary's model class.
    """
    idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.3,
                                      random_state=seed)
    sc = StandardScaler().fit(V[idx_tr])
    Vtr, Vte = sc.transform(V[idx_tr]), sc.transform(V[idx_te])
    dec = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=3000,
                       random_state=seed, early_stopping=False)
    dec.fit(Vtr, X[idx_tr])
    Xhat = dec.predict(Vte)
    # mean R^2 across features, floored at 0 per feature: a negative R^2 means
    # the attack did worse than predicting the mean, i.e. recovered nothing
    per_feat = [max(0.0, r2_score(X[idx_te][:, j], Xhat[:, j]))
                for j in range(X.shape[1])]
    recon_r2 = float(np.mean(per_feat))
    # sensitive attribute recovered from the RECONSTRUCTION, not the interface
    try:
        clf = LogisticRegression(max_iter=2000).fit(Xhat, sens[idx_te])
        sens_auc = float(roc_auc_score(sens[idx_te], clf.predict_proba(Xhat)[:, 1]))
    except Exception:
        sens_auc = float("nan")
    return recon_r2, sens_auc


# ---------------------------------------------------------------------------
# C. Membership inference
# ---------------------------------------------------------------------------

def membership_attack(model, Xin, yin, Xout, yout, seed):
    """Yeom loss threshold and a learned attack on per-record signals.

    Members are records in the client's own training partition; non-members are
    held-out records the client never saw. Both AUCs are reported; 0.5 is
    chance and is the desired outcome.
    """
    def signals(X, y):
        _, _, _, _, z = forward(model, X)
        p = softmax(z)
        eps = 1e-12
        conf = p[np.arange(len(y)), y]
        loss = -np.log(np.clip(conf, eps, 1.0))
        margin = conf - p.max(axis=1) * (p.argmax(axis=1) != y)
        return np.column_stack([loss, conf, margin])

    s_in, s_out = signals(Xin, yin), signals(Xout, yout)
    n = min(len(s_in), len(s_out))
    rng = np.random.default_rng(seed)
    s_in = s_in[rng.choice(len(s_in), n, replace=False)]
    s_out = s_out[rng.choice(len(s_out), n, replace=False)]
    S = np.vstack([s_in, s_out])
    m = np.concatenate([np.ones(n), np.zeros(n)])
    # Yeom: threshold on loss alone, lower loss => member
    yeom_auc = float(roc_auc_score(m, -S[:, 0]))
    # stronger: learned attack on all three signals
    itr, ite = train_test_split(np.arange(len(m)), test_size=0.4,
                                random_state=seed, stratify=m)
    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000,
                        random_state=seed)
    clf.fit(S[itr], m[itr])
    learned_auc = float(roc_auc_score(m[ite], clf.predict_proba(S[ite])[:, 1]))
    return yeom_auc, learned_auc


def main():
    X, y, sens, source = load_german()
    d = X.shape[1]
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.25,
                                          random_state=seed, stratify=y)
        Xtr, ytr = X[idx_tr], y[idx_tr]
        Xte, yte, ste = X[idx_te], y[idx_te], sens[idx_te]
        full_parts = dirichlet_partition(ytr, K, ALPHA, rng)
        parts, local_tests = [], []
        for i in range(K):
            cut = int(0.8 * len(full_parts[i]))
            parts.append(full_parts[i][:cut])
            local_tests.append(full_parts[i][cut:])
        for method in ("splitml", "mergeml"):
            models = train_federated(method, parts, Xtr, ytr, d, seed)
            name = "splitml_h1" if method == "splitml" else "mergeml_logits"
            V = interfaces(models, Xte)[name]
            recon_r2, inv_auc = inversion_attack(V, Xte, ste, seed)
            yeom, learned = membership_attack(
                models[0], Xtr[parts[0]], ytr[parts[0]], Xte, yte, seed)
            rows.append({"seed": seed, "exposure": name,
                         "inversion_recon_r2": recon_r2,
                         "inversion_sens_auc": inv_auc,
                         "mia_yeom_auc": yeom,
                         "mia_learned_auc": learned})
        print("seed %d done" % seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "attacks_stronger_raw.csv"), index=False)
    summ = (df.groupby("exposure")[["inversion_recon_r2", "inversion_sens_auc",
                                    "mia_yeom_auc", "mia_learned_auc"]]
            .agg(["mean", "std"]))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(os.path.join(RESULTS, "attacks_stronger.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
