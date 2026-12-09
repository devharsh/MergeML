"""Schema-heterogeneity experiment for MergeML (reviewer-requested).

Motivation
----------
MergeML's distinguishing functional claim is *schema freedom*: because the
input-side extractor f_{phi_i} is private and per-client, clients may hold
DIFFERENT input feature spaces. A shared input-side layer (SplitML, FedAvg)
cannot: averaging W1 requires every client to agree on the input dimension
and on the meaning of every column.

The main experiment in experiment.py partitions a single 61-feature matrix by
label only, so every client shares an identical schema and this claim is never
exercised. This script builds a genuinely heterogeneous-schema federation and
measures what each architecture can and cannot do in it.

Design
------
Each client i receives a feature subset S_i = CORE u PRIVATE_i, where CORE is a
small set of columns every silo records (shared attributes such as amount and
duration) and PRIVATE_i is a disjoint slice of the remaining columns. Client i
therefore has its own input dimension d_i = |S_i|.

Methods compared
----------------
  local        : no sharing. Works natively (each client owns its schema).
  mergeml      : average the output-side head (W3,b3), shape (H2,2), which is
                 INDEPENDENT of d_i. Works natively across heterogeneous
                 schemas -- no padding, no schema disclosure.
  splitml_pad  : input-side sharing (W1,b1) is shape (d,H1) and cannot be
                 averaged across different d_i. To run at all, clients must
                 first agree on a UNION schema and zero-fill columns they do
                 not hold. We implement that workaround, which is the generous
                 reading of SplitML in this setting: it costs a schema
                 disclosure (every client learns the union column set) and
                 imputes absent features.
  fedavg_pad   : same union-schema padding, all layers averaged.

Reported
--------
Local-test and global-test accuracy per method, plus whether the method runs
WITHOUT schema alignment. Written to results/schema_heterogeneous.csv.

Run:  python3 experiment_schema.py
"""
import os
import numpy as np
import pandas as pd

import experiment as E  # reuse loader, init/forward/sgd/accuracy, constants

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

CORE_FRAC = 0.20  # fraction of columns every client holds

# Only the head is schema-independent; that is the whole point.
SHARE = {
    "local": [],
    "mergeml": ["W3", "b3"],
    "splitml_pad": ["W1", "b1"],
    "fedavg_pad": ["W1", "b1", "W2", "b2", "W3", "b3"],
}
NEEDS_ALIGNMENT = {"local": False, "mergeml": False,
                   "splitml_pad": True, "fedavg_pad": True}


def make_schemas(d, k, rng):
    """Return per-client column index arrays: shared core + disjoint private."""
    perm = rng.permutation(d)
    n_core = max(1, int(round(CORE_FRAC * d)))
    core, rest = perm[:n_core], perm[n_core:]
    chunks = np.array_split(rest, k)
    return [np.sort(np.concatenate([core, c])) for c in chunks]


def project(X, cols, d_union=None):
    """Client view of X. If d_union is given, zero-fill into the union space."""
    if d_union is None:
        return X[:, cols]
    Z = np.zeros((X.shape[0], d_union))
    Z[:, cols] = X[:, cols]
    return Z


def train(method, parts, schemas, Xtr, ytr, seed):
    """Train K clients; average only SHARE[method]. Returns per-client models."""
    rng = np.random.default_rng(1000 + seed)
    pad = NEEDS_ALIGNMENT[method]
    d_union = Xtr.shape[1]
    dims = [d_union if pad else len(s) for s in schemas]
    models = [E.init_params(dims[i], rng) for i in range(E.K)]
    if method != "local":  # common init for the shared keys
        for key in SHARE[method]:
            for m in models[1:]:
                m[key] = models[0][key].copy()
    w = np.array([len(parts[i]) for i in range(E.K)], dtype=float)
    w /= w.sum()
    views = [project(Xtr, schemas[i], d_union if pad else None)
             for i in range(E.K)]
    for _ in range(E.ROUNDS):
        for i in range(E.K):
            idx = parts[i]
            E.sgd_epochs(models[i], views[i][idx], ytr[idx], rng,
                         E.LOCAL_EPOCHS)
        for key in SHARE[method]:
            avg = sum(w[i] * models[i][key] for i in range(E.K))
            for m in models:
                m[key] = avg.copy()
    return models


def main():
    X, y, sens, source = E.load_german()
    rows = []
    for seed in E.SEEDS:
        rng = np.random.default_rng(seed)
        from sklearn.model_selection import train_test_split
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.25,
                                    random_state=seed, stratify=y)
        Xtr, ytr, Xte, yte = X[itr], y[itr], X[ite], y[ite]
        schemas = make_schemas(X.shape[1], E.K, rng)
        full = E.dirichlet_partition(ytr, E.K, E.ALPHA, rng)
        parts, local_tests = [], []
        for i in range(E.K):
            cut = int(0.8 * len(full[i]))
            parts.append(full[i][:cut])
            local_tests.append(full[i][cut:])
        for method in SHARE:
            pad = NEEDS_ALIGNMENT[method]
            d_union = X.shape[1]
            models = train(method, parts, schemas, Xtr, ytr, seed)
            for i in range(E.K):
                vtr = project(Xtr, schemas[i], d_union if pad else None)
                vte = project(Xte, schemas[i], d_union if pad else None)
                rows.append({
                    "seed": seed, "method": method, "client": i,
                    "d_i": (d_union if pad else len(schemas[i])),
                    "schema_size": len(schemas[i]),
                    "needs_alignment": NEEDS_ALIGNMENT[method],
                    "local_test_acc": E.accuracy(
                        models[i], vtr[local_tests[i]], ytr[local_tests[i]]),
                    "global_test_acc": E.accuracy(models[i], vte, yte)})
        print("seed %d done (schema sizes: %s)"
              % (seed, [len(s) for s in schemas]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "schema_heterogeneous_raw.csv"),
              index=False)
    summ = (df.groupby("method")[["local_test_acc", "global_test_acc"]]
            .agg(["mean", "std"]))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ["needs_alignment"] = summ["method"].map(NEEDS_ALIGNMENT)
    summ.to_csv(os.path.join(RESULTS, "schema_heterogeneous.csv"), index=False)
    print("\n=== heterogeneous-schema federation (%d clients, disjoint "
          "private features + %d%% shared core) ===" % (E.K, CORE_FRAC * 100))
    for _, r in summ.iterrows():
        print("%-12s local %.3f+/-%.3f  global %.3f+/-%.3f  "
              "needs schema alignment: %s"
              % (r["method"], r["local_test_acc_mean"], r["local_test_acc_std"],
                 r["global_test_acc_mean"], r["global_test_acc_std"],
                 r["needs_alignment"]))
    print("\nNote: splitml_pad/fedavg_pad only run after clients agree on a "
          "union schema and zero-fill missing columns. MergeML requires no "
          "such alignment: the averaged head (H2 x 2) is independent of d_i.")


if __name__ == "__main__":
    main()
