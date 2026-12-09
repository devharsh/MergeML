"""Encrypted collaborative inference: proof-of-concept cost and accuracy.

Motivation
----------
The contribution list claims three protocols, the third being encrypted
collaborative inference: the querier's features stay encrypted while a peer
evaluates its private extractor homomorphically. Reviewers correctly observed
that this protocol was described but never implemented or benchmarked, and that
it is the expensive direction, because it requires evaluating a multi-layer
extractor under CKKS with polynomial substitutes for ReLU.

This script measures the two costs that determine whether the protocol is
practical, and it is deliberately honest about the fact that the answer is
partly negative.

  Part A (runs anywhere, no CKKS needed)
      The accuracy cost of replacing ReLU with a degree-2 or degree-3
      polynomial on a calibrated domain, measured on the real trained
      extractor. This is the "lossy" half of the reviewer's objection.

  Part B (needs TenSEAL)
      The measured latency, ciphertext size, and multiplicative depth of one
      encrypted query through the extractor, at the parameter sets the paper
      already benchmarks and at the deeper set the protocol actually needs.

Part B also establishes a result worth stating plainly: the CKKS parameters
used for *training* in this paper carry two usable multiplicative levels,
because training only needs a plaintext-weighted sum. Inference through a
d -> 16 -> 8 extractor needs four. The training parameter set therefore cannot
run the inference protocol at all, and the protocol requires either a deeper
modulus chain at larger ring dimension, or client-aided refresh between layers.

    python3 experiment_inference.py            # both parts if tenseal present
    python3 experiment_inference.py --no-ckks  # Part A only

Writes results/inference_accuracy.csv and results/inference_runtime.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
os.makedirs(R, exist_ok=True)

SEED = 0
D_IN, H1, H2, N_CLASS = 61, 16, 8, 2

# Depth accounting for one encrypted query through the private extractor.
# Layer i costs one level for the plaintext-weight matvec, plus the depth of
# the activation polynomial: degree 2 (squaring) costs 1, degree 3 Horner
# costs 2. MergeML's extractor is D_IN -> H1 -> H2, so two layers.
# degree 2 costs 1 level (one squaring); degree 4 costs 2 (x^2 then square it).
# Odd degrees are pointless here: ReLU(x)=(x+|x|)/2 on a symmetric interval has
# its odd part captured exactly by the linear term, and |x| is even, so the
# degree-3 fit is numerically identical to the degree-2 fit.
DEPTH = {2: 2 * (1 + 1), 4: 2 * (1 + 2)}


# ----------------------------------------------------------------- Part A ---
def fit_poly_relu(degree, lo, hi, m=2048):
    """Least-squares polynomial fit to ReLU on [lo, hi], monomial basis."""
    x = np.linspace(lo, hi, m)
    V = np.vander(x, degree + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(V, np.maximum(x, 0.0), rcond=None)
    err = np.abs(V @ coef - np.maximum(x, 0.0))
    return coef, float(err.max()), float(err.mean())


def polyval(coef, X):
    out = np.zeros_like(X)
    for j, c in enumerate(coef):
        out = out + c * (X ** j)
    return out


def part_a(_rng_unused, seeds=(0, 1, 2, 3, 4), epochs=100):
    """Accuracy cost of the polynomial activation, on the real trained net.

    Trained for the same effective number of epochs as the main experiment
    (ROUNDS x LOCAL_EPOCHS = 100), and scored with AUC as well as accuracy,
    because German credit is 70/30 so accuracy alone sits near the
    majority-class baseline and hides what the substitution does.
    """
    from sklearn.metrics import roc_auc_score
    from experiment import load_german, init_params, sgd_epochs, softmax

    X, y, _, _ = load_german()
    per_deg = {2: [], 4: []}
    exact_acc, exact_auc = [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        cut = int(0.8 * len(y))
        tr, te = idx[:cut], idx[cut:]
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

        p = init_params(Xtr.shape[1], rng)
        p = sgd_epochs(p, Xtr, ytr, rng, epochs=epochs)

        z1 = Xte @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"];  a2 = np.maximum(z2, 0)
        pr = softmax(a2 @ p["W3"] + p["b3"])
        exact_acc.append(float((pr.argmax(1) == yte).mean()))
        exact_auc.append(float(roc_auc_score(yte, pr[:, 1])))

        t1 = Xtr @ p["W1"] + p["b1"]
        t2 = np.maximum(t1, 0) @ p["W2"] + p["b2"]
        R1 = float(np.abs(t1).max()) * 1.25
        R2 = float(np.abs(t2).max()) * 1.25

        for degree in (2, 4):
            c1, mx1, _ = fit_poly_relu(degree, -R1, R1)
            c2, mx2, _ = fit_poly_relu(degree, -R2, R2)
            pa1 = polyval(c1, z1)
            pz2 = pa1 @ p["W2"] + p["b2"]
            pa2 = polyval(c2, pz2)
            prp = softmax(pa2 @ p["W3"] + p["b3"])
            per_deg[degree].append((
                float((prp.argmax(1) == yte).mean()),
                float(roc_auc_score(yte, prp[:, 1])),
                mx1, mx2, R1, R2,
                int((np.abs(z1) > R1).sum() + (np.abs(pz2) > R2).sum()),
            ))

    base = float(max(y.mean(), 1 - y.mean()))
    print(f"  majority-class baseline accuracy {base:.4f} "
          f"(so read AUC, not accuracy)")
    print(f"  exact activations: acc {np.mean(exact_acc):.4f}"
          f" +-{np.std(exact_acc):.4f}   AUC {np.mean(exact_auc):.4f}"
          f" +-{np.std(exact_auc):.4f}")

    rows = []
    for degree in (2, 4):
        a = np.array([r[0] for r in per_deg[degree]])
        u = np.array([r[1] for r in per_deg[degree]])
        r0 = per_deg[degree][0]
        rows.append({
            "degree": degree, "seeds": len(seeds), "epochs": epochs,
            "majority_baseline_acc": round(base, 4),
            "acc_exact_mean": round(float(np.mean(exact_acc)), 4),
            "acc_poly_mean": round(float(a.mean()), 4),
            "acc_poly_std": round(float(a.std()), 4),
            "auc_exact_mean": round(float(np.mean(exact_auc)), 4),
            "auc_exact_std": round(float(np.std(exact_auc)), 4),
            "auc_poly_mean": round(float(u.mean()), 4),
            "auc_poly_std": round(float(u.std()), 4),
            "auc_drop_paired_mean": round(float(np.mean(np.array(exact_auc) - u)), 4),
            "auc_drop_paired_std": round(float(np.std(np.array(exact_auc) - u)), 4),
            "domain_layer1": round(r0[4], 3), "domain_layer2": round(r0[5], 3),
            "max_fit_err_layer1": round(r0[2], 4),
            "max_fit_err_layer2": round(r0[3], 4),
            "test_domain_violations": sum(r[6] for r in per_deg[degree]),
            "mult_depth_required": DEPTH[degree],
        })
        print(f"  degree {degree}: acc {a.mean():.4f} +-{a.std():.4f}   "
              f"AUC {u.mean():.4f} +-{u.std():.4f}  "
              f"(paired AUC drop {np.mean(np.array(exact_auc) - u):+.4f}"
              f" +-{np.std(np.array(exact_auc) - u):.4f})  "
              f"depth {DEPTH[degree]}  fit err {r0[2]:.3f}/{r0[3]:.3f}")

    path = os.path.join(R, "inference_accuracy.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, HERE)}")
    return rows


# ----------------------------------------------------------------- Part B ---
PARAM_SETS = [
    # (ring dimension, coeff modulus bits, label)
    (8192, [60, 40, 40, 60], "training set used elsewhere in this paper"),
    (16384, [60, 40, 40, 40, 40, 60], "minimum for degree 2 (needs 4 levels)"),
    (16384, [60, 40, 40, 40, 40, 40, 60], "degree 2 with one spare level"),
    (32768, [60] + [40] * 6 + [60], "degree 2 at N=32768 (6 levels; degree 4 fits at N=16384, see experiment_inference_deg4.py)"),
]


def part_b(reps=10):
    try:
        import tenseal as ts
    except ImportError:
        print("  tenseal not installed; skipping Part B "
              "(run locally to fill results/inference_runtime.csv)")
        return []

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(size=(D_IN, H1)) / np.sqrt(D_IN)
    W2 = rng.normal(size=(H1, H2)) / np.sqrt(H1)
    rows = []

    for poly_n, chain, label in PARAM_SETS:
        usable = len(chain) - 2
        try:
            ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_n,
                             coeff_mod_bit_sizes=chain)
            ctx.global_scale = 2 ** 40
            ctx.generate_galois_keys()
            ctx.generate_relin_keys()
        except Exception as e:
            print(f"  {label}: context rejected ({e})")
            continue

        x = rng.normal(size=D_IN)
        enc_t, layer_t, dec_t, ct_kb = [], [], [], None
        depth_ok = usable >= DEPTH[2]

        for _ in range(reps):
            t0 = time.perf_counter()
            ct = ts.ckks_vector(ctx, x.tolist())
            enc_t.append((time.perf_counter() - t0) * 1e3)
            if ct_kb is None:
                ct_kb = len(ct.serialize()) / 1024

            t0 = time.perf_counter()
            try:
                h = ct.matmul(W1.tolist())     # level 1
                h = h * h                      # degree-2 activation, level 2
                h = h.matmul(W2.tolist())      # level 3
                h = h * h                      # level 4
                ok = True
            except Exception:
                ok = False
            layer_t.append((time.perf_counter() - t0) * 1e3)

            if ok:
                t0 = time.perf_counter()
                h.decrypt()
                dec_t.append((time.perf_counter() - t0) * 1e3)

        row = {
            "poly_n": poly_n,
            "coeff_mod_bits": "-".join(map(str, chain)),
            "usable_levels": usable,
            "depth_required_deg2": DEPTH[2],
            "depth_sufficient": int(depth_ok),
            "ct_kb": round(ct_kb, 1) if ct_kb else None,
            "enc_ms": round(float(np.mean(enc_t)), 2),
            "extractor_ms": round(float(np.mean(layer_t)), 2) if layer_t else None,
            "dec_ms": round(float(np.mean(dec_t)), 2) if dec_t else None,
            "query_ms_total": (round(float(np.mean(enc_t) + np.mean(layer_t)
                                          + (np.mean(dec_t) if dec_t else 0)), 2)
                               if dec_t else None),
            "label": label,
        }
        rows.append(row)
        print(f"  N={poly_n:5d} levels={usable} "
              f"{'OK ' if depth_ok else 'TOO SHALLOW'} "
              f"ct={row['ct_kb']}KB query={row['query_ms_total']}ms  [{label}]")

    if rows:
        path = os.path.join(R, "inference_runtime.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  wrote {os.path.relpath(path, HERE)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ckks", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    print("Part A: polynomial-activation accuracy cost (no CKKS needed)")
    part_a(rng)
    print()
    if not args.no_ckks:
        print("Part B: encrypted query latency and depth")
        part_b()


if __name__ == "__main__":
    main()
