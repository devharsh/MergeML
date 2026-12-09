"""MergeML experiments: partial-layer federated averaging on German credit.

Compares four weight-sharing strategies with K=3 clients on a non-IID
label-skew partition of the Statlog German Credit dataset (UCI id=144,
fallback: sklearn fetch_openml('credit-g')):

  local    : no sharing (local-only baselines)
  mergeml  : average only the OUTPUT-side layer (W3, b3) each round
  splitml  : average only the INPUT-side layer (W1, b1) each round
  fedavg   : average all layers each round

plus linear-probe leakage proxies:
  feature probe: recover a sensitive input attribute (female indicator) from
    the vector exposed by each architecture (input-side representation h1 for
    SplitML-style exposure, output logits z for MergeML-style exposure)
  label probe: recover the true label from the same exposed vectors.

All results are written to results/*.csv. Only those numbers go in the paper.
"""
import os
import json
import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
K = 3                # clients
ROUNDS = 100         # communication rounds
LOCAL_EPOCHS = 1     # local epochs per round (low, to limit client drift)
ATTACK_ROUNDS = 10   # update-leakage attack uses these early rounds
BATCH = 32
LR = 0.05
H1, H2 = 16, 8       # hidden widths; net: d -> H1 -> H2 -> 2
ALPHA = 1.0          # Dirichlet label-skew concentration
MIN_PER_CLIENT = 60  # resample partition until every client has this many


def load_german():
    """Return X (numpy, standardized one-hot), y (0/1, 1=bad), sens (female)."""
    cache = os.path.join(RESULTS, "german_cache.parquet")
    df = None
    if os.path.exists(cache):
        blob = pd.read_parquet(cache)
        y = blob.pop("__label__").values.astype(int)
        sens = blob.pop("__sens__").values.astype(int)
        df, source = blob, "ucimlrepo id=144 (cached)"
        from sklearn.preprocessing import StandardScaler
        Xenc = pd.get_dummies(df, drop_first=False).astype(float)
        X = StandardScaler().fit_transform(Xenc.values)
        print("data source: %s, X %s, bad rate %.3f, female rate %.3f"
              % (source, X.shape, y.mean(), sens.mean()))
        return X.astype(np.float64), y, sens, source
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=144)
        Xdf = ds.data.features.copy()
        ydf = ds.data.targets.copy()
        y = (ydf.iloc[:, 0].astype(int).values == 2).astype(int)  # 2 = bad
        # Attribute9 (personal status and sex): A92, A95 are female.
        col9 = [c for c in Xdf.columns if "9" in str(c)]
        stat = Xdf[col9[0]].astype(str) if col9 else None
        sens = stat.isin(["A92", "A95"]).astype(int).values
        df = Xdf
        source = "ucimlrepo id=144"
    except Exception as e:
        print("ucimlrepo failed (%s); falling back to fetch_openml" % e)
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
        df = bunch.data.copy()
        y = (bunch.target.astype(str).values == "bad").astype(int)
        sens = df["personal_status"].astype(str).str.contains("female").astype(int).values
        source = "fetch_openml credit-g"
    blob = df.copy()
    blob["__label__"] = y
    blob["__sens__"] = sens
    try:
        blob.to_parquet(cache)
    except Exception:
        pass
    from sklearn.preprocessing import StandardScaler
    Xenc = pd.get_dummies(df, drop_first=False).astype(float)
    X = StandardScaler().fit_transform(Xenc.values)
    print("data source: %s, X %s, bad rate %.3f, female rate %.3f"
          % (source, X.shape, y.mean(), sens.mean()))
    return X.astype(np.float64), y, sens, source


def dirichlet_partition(y, k, alpha, rng):
    """Label-skew Dirichlet partition with a minimum-size guard."""
    for _ in range(200):
        idx = [[] for _ in range(k)]
        for c in np.unique(y):
            cls = np.where(y == c)[0]
            rng.shuffle(cls)
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p)[:-1] * len(cls)).astype(int)
            for i, part in enumerate(np.split(cls, cuts)):
                idx[i].extend(part.tolist())
        if min(len(a) for a in idx) >= MIN_PER_CLIENT:
            break
    out = []
    for i in range(k):
        a = np.array(sorted(idx[i]))
        rng.shuffle(a)
        out.append(a)
    return out


def init_params(d, rng):
    s1, s2, s3 = np.sqrt(2.0 / d), np.sqrt(2.0 / H1), np.sqrt(2.0 / H2)
    return {
        "W1": rng.normal(0, s1, (d, H1)), "b1": np.zeros(H1),
        "W2": rng.normal(0, s2, (H1, H2)), "b2": np.zeros(H2),
        "W3": rng.normal(0, s3, (H2, 2)), "b3": np.zeros(2),
    }


def forward(p, X):
    z1 = X @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
    z2 = a1 @ p["W2"] + p["b2"]; a2 = np.maximum(z2, 0)
    z3 = a2 @ p["W3"] + p["b3"]
    return z1, a1, z2, a2, z3


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sgd_epochs(p, X, y, rng, epochs):
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = order[s:s + BATCH]
            Xb, yb = X[b], y[b]
            z1, a1, z2, a2, z3 = forward(p, Xb)
            probs = softmax(z3)
            g3 = probs.copy(); g3[np.arange(len(yb)), yb] -= 1.0
            g3 /= len(yb)
            gW3 = a2.T @ g3; gb3 = g3.sum(0)
            g2 = (g3 @ p["W3"].T) * (z2 > 0)
            gW2 = a1.T @ g2; gb2 = g2.sum(0)
            g1 = (g2 @ p["W2"].T) * (z1 > 0)
            gW1 = Xb.T @ g1; gb1 = g1.sum(0)
            p["W3"] -= LR * gW3; p["b3"] -= LR * gb3
            p["W2"] -= LR * gW2; p["b2"] -= LR * gb2
            p["W1"] -= LR * gW1; p["b1"] -= LR * gb1
    return p


def accuracy(p, X, y):
    return float((forward(p, X)[4].argmax(1) == y).mean())


SHARE = {"local": [], "mergeml": ["W3", "b3"], "splitml": ["W1", "b1"],
         "fedavg": ["W1", "b1", "W2", "b2", "W3", "b3"]}


def train_federated(method, parts, Xtr, ytr, d, seed, update_log=None,
                    trace=None):
    """Each client owns a full model; only SHARE[method] keys are averaged.

    If trace is a dict with keys local_tests, Xte, yte, rows, the per-round
    mean local-test and global-test accuracies over the K clients are
    appended to trace["rows"] (used by --trace to log convergence). The
    evaluation consumes no randomness, so traced runs produce bit-identical
    models to untraced runs with the same seed.

    Averaging the shared keys with client-count weights is exactly what the
    server does homomorphically on CKKS ciphertexts in MergeML/SplitML; here
    it runs in plaintext because CKKS averaging is numerically exact to
    ~1e-7, so accuracy is unaffected (see paper Sec. security discussion).

    If update_log is a list, the flattened plaintext shared-slice update of
    every client at every round is appended together with that client's
    local label rate: this is exactly what a curious server would see if the
    protocol did NOT encrypt, and feeds the label-mixture recovery attack.
    """
    rng = np.random.default_rng(1000 + seed)
    models = [init_params(d, rng) for _ in range(K)]
    if method != "local":  # common init for shared keys, as in FedAvg
        for k in SHARE[method]:
            for m in models[1:]:
                m[k] = models[0][k].copy()
    weights = np.array([len(parts[i]) for i in range(K)], dtype=float)
    weights /= weights.sum()
    for r in range(ROUNDS):
        before = {k: models[0][k].copy() for k in SHARE[method]}
        for i in range(K):
            sgd_epochs(models[i], Xtr[parts[i]], ytr[parts[i]], rng,
                       LOCAL_EPOCHS)
        if update_log is not None and SHARE[method]:
            for i in range(K):
                upd = np.concatenate([
                    (models[i][k] - before[k]).ravel()
                    for k in SHARE[method]])
                update_log.append(
                    (seed, r, i, float(ytr[parts[i]].mean()), upd))
        for key in SHARE[method]:
            avg = sum(w * m[key] for w, m in zip(weights, models))
            for m in models:
                m[key] = avg.copy()
        if trace is not None:
            loc = np.mean([accuracy(models[i], Xtr[trace["local_tests"][i]],
                                    ytr[trace["local_tests"][i]])
                           for i in range(K)])
            glo = np.mean([accuracy(models[i], trace["Xte"], trace["yte"])
                           for i in range(K)])
            trace["rows"].append({"seed": seed, "method": method,
                                  "round": r, "local_test_acc_mean": loc,
                                  "global_test_acc_mean": glo})
    return models


def update_leakage_r2(update_log):
    """Label-mixture recovery from plaintext shared-slice updates.

    A ridge-regression adversary maps a client's one-round shared-slice
    update to that client's local label rate. Grouped by seed: train on
    four seeds, test on the held-out seed, repeated over all seeds.
    Returns per-fold R2 scores.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    keep = [u for u in update_log if u[1] < ATTACK_ROUNDS]
    seeds = np.array([u[0] for u in keep])
    target = np.array([u[3] for u in keep])
    feats = np.stack([u[4] for u in keep])
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = np.hstack([feats / np.maximum(norms, 1e-12), np.log(norms)])
    scores = []
    for s in np.unique(seeds):
        tr, te = seeds != s, seeds == s
        sc = StandardScaler().fit(feats[tr])
        reg = Ridge(alpha=1.0).fit(sc.transform(feats[tr]), target[tr])
        scores.append(
            (int(s), float(r2_score(target[te],
                                    reg.predict(sc.transform(feats[te]))))))
    return scores


def probe_auc(V, t, seed, kind="linear"):
    """AUC of a probe predicting binary t from vectors V. kind='linear' uses
    logistic regression (the first-order leakage floor); kind='mlp' uses a
    nonlinear MLP as a stronger-attacker check on the same vectors/split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    if len(np.unique(t)) < 2:
        return np.nan
    Vtr, Vte, ttr, tte = train_test_split(
        V, t, test_size=0.5, random_state=seed, stratify=t)
    if kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000,
                            random_state=seed).fit(Vtr, ttr)
    else:
        clf = LogisticRegression(max_iter=2000).fit(Vtr, ttr)
    return float(roc_auc_score(tte, clf.predict_proba(Vte)[:, 1]))


def main():
    from sklearn.model_selection import train_test_split
    X, y, sens, source = load_german()
    d = X.shape[1]
    acc_rows, leak_rows = [], []
    upd_logs = {"splitml": [], "mergeml": []}
    comm_rows = []
    # deterministic parameter counts shared per round per client
    counts = {"local": 0,
              "mergeml": H2 * 2 + 2,
              "splitml": d * H1 + H1,
              "fedavg": d * H1 + H1 + H1 * H2 + H2 + H2 * 2 + 2}
    for m, c in counts.items():
        comm_rows.append({"method": m, "params_shared_per_round": c})
    pd.DataFrame(comm_rows).to_csv(
        os.path.join(RESULTS, "communication.csv"), index=False)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx_tr, idx_te = train_test_split(
            np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
        Xtr, ytr = X[idx_tr], y[idx_tr]
        Xte, yte, ste = X[idx_te], y[idx_te], sens[idx_te]
        full_parts = dirichlet_partition(ytr, K, ALPHA, rng)
        # per-client 80/20 split: train federated on the 80%, evaluate each
        # client on its own held-out 20% (local-distribution test) and on
        # the global stratified test set.
        parts, local_tests = [], []
        for i in range(K):
            cut = int(0.8 * len(full_parts[i]))
            parts.append(full_parts[i][:cut])
            local_tests.append(full_parts[i][cut:])
        for method in ["local", "mergeml", "splitml", "fedavg"]:
            models = train_federated(method, parts, Xtr, ytr, d, seed,
                                     update_log=upd_logs.get(method))
            for i in range(K):
                acc_rows.append({
                    "seed": seed, "method": method, "client": i,
                    "n_train": len(parts[i]),
                    "bad_rate": float(ytr[parts[i]].mean()),
                    "local_test_acc": accuracy(
                        models[i], Xtr[local_tests[i]], ytr[local_tests[i]]),
                    "global_test_acc": accuracy(models[i], Xte, yte)})
            # Leakage probes on the interface vector each architecture
            # actually shares: the common input-side representation h1 for
            # SplitML, the decision-side logits for MergeML.
            if method in ("splitml", "mergeml"):
                z1, a1, z2, a2, z3 = forward(models[0], Xte)
                V = a1 if method == "splitml" else z3
                name = "splitml_h1" if method == "splitml" else "mergeml_logits"
                leak_rows.append({
                    "seed": seed, "exposure": name,
                    "dim": int(V.shape[1]),
                    "feature_probe_auc": probe_auc(V, ste, seed),
                    "feature_probe_auc_mlp": probe_auc(V, ste, seed, "mlp"),
                    "label_probe_auc": probe_auc(V, yte, seed)})
        print("seed %d done" % seed)

    acc = pd.DataFrame(acc_rows)
    acc.to_csv(os.path.join(RESULTS, "accuracy_raw.csv"), index=False)
    summary = (acc.groupby("method")[["local_test_acc", "global_test_acc"]]
               .agg(["mean", "std"]))
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(RESULTS, "accuracy_summary.csv"), index=False)
    leak = pd.DataFrame(leak_rows)
    leak.to_csv(os.path.join(RESULTS, "leakage_raw.csv"), index=False)
    lsum = (leak.groupby("exposure")[["feature_probe_auc",
            "feature_probe_auc_mlp", "label_probe_auc"]]
            .agg(["mean", "std"]))
    lsum.columns = ["_".join(c) for c in lsum.columns]
    lsum.reset_index().to_csv(
        os.path.join(RESULTS, "leakage_summary.csv"), index=False)
    # Label-mixture recovery from plaintext shared-slice round updates.
    upd_rows = []
    for method, log in upd_logs.items():
        for s, r2 in update_leakage_r2(log):
            upd_rows.append({"method": method, "held_out_seed": s,
                             "label_mixture_r2": r2})
    upd = pd.DataFrame(upd_rows)
    upd.to_csv(os.path.join(RESULTS, "update_leakage_raw.csv"), index=False)
    usum = (upd.groupby("method")["label_mixture_r2"]
            .agg(["mean", "std"]).reset_index()
            .rename(columns={"mean": "r2_mean", "std": "r2_std"}))
    usum.to_csv(os.path.join(RESULTS, "update_leakage_summary.csv"),
                index=False)
    meta = {"seeds": SEEDS, "K": K, "rounds": ROUNDS,
            "local_epochs": LOCAL_EPOCHS, "batch": BATCH, "lr": LR,
            "hidden": [H1, H2], "dirichlet_alpha": ALPHA,
            "input_dim": int(d), "data_source": source}
    with open(os.path.join(RESULTS, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(summary.to_string(index=False))
    print(lsum.reset_index().to_string(index=False))
    print(usum.to_string(index=False))


def convergence_trace(seed=0):
    """Log per-round mean local/global test accuracy for one config (the
    given seed, all four sharing strategies) to results/convergence_trace.csv.

    Reproduces main()'s data preparation for that seed exactly, so the
    final-round models coincide with the ones behind accuracy_raw.csv.
    Kill-safe: strategies already present in the CSV are skipped, and the
    CSV is flushed after each strategy completes.
    """
    from sklearn.model_selection import train_test_split
    out = os.path.join(RESULTS, "convergence_trace.csv")
    done_rows, done_methods = [], set()
    if os.path.exists(out):
        old = pd.read_csv(out)
        done_rows = old.to_dict("records")
        done_methods = set(old[old["seed"] == seed]["method"].unique())
    X, y, sens, source = load_german()
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    idx_tr, idx_te = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
    Xtr, ytr = X[idx_tr], y[idx_tr]
    Xte, yte = X[idx_te], y[idx_te]
    full_parts = dirichlet_partition(ytr, K, ALPHA, rng)
    parts, local_tests = [], []
    for i in range(K):
        cut = int(0.8 * len(full_parts[i]))
        parts.append(full_parts[i][:cut])
        local_tests.append(full_parts[i][cut:])
    for method in ["local", "mergeml", "splitml", "fedavg"]:
        if method in done_methods:
            print("trace: skip %s (done)" % method)
            continue
        trace = {"local_tests": local_tests, "Xte": Xte, "yte": yte,
                 "rows": []}
        train_federated(method, parts, Xtr, ytr, d, seed, trace=trace)
        done_rows.extend(trace["rows"])
        pd.DataFrame(done_rows).to_csv(out, index=False)
        print("trace: %s done (%d rounds), final local %.3f global %.3f"
              % (method, ROUNDS, trace["rows"][-1]["local_test_acc_mean"],
                 trace["rows"][-1]["global_test_acc_mean"]))
    print("trace written: %s" % out)


if __name__ == "__main__":
    import sys
    if "--trace" in sys.argv:
        convergence_trace(seed=0)
    else:
        main()
