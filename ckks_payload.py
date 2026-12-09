"""CKKS payload microbenchmark for MergeML: encrypts round-update payloads of
the REAL sizes measured in results/communication.csv (18 head params for
MergeML-style sharing, 992 input-side params for SplitML-style, 1146 for full
FedAvg) at ring dimensions N=8192 and N=16384, and times the exact operations
the protocols perform: encryption, ciphertext addition, plaintext-scalar
multiplication (the n_i/n weighting), and decryption, plus the serialized
ciphertext size and the end-to-end numerical error of the encrypted weighted
average of K=3 client vectors against the plaintext average.

Client weights are the real seed-0 client sizes from results/accuracy_raw.csv
(121/133/344 of 598). Results -> results/ckks_payload.csv (one row per
(N, payload) config; kill-safe: finished configs are skipped on rerun).

Every payload number quoted in the paper comes from this CSV.
"""
import os
import time

import numpy as np
import pandas as pd
import tenseal as ts

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "ckks_payload.csv")
REPS = 20
K = 3
# real per-client training-set sizes, seed 0 (results/accuracy_raw.csv)
N_TRAIN = np.array([121.0, 133.0, 344.0])
WEIGHTS = N_TRAIN / N_TRAIN.sum()

CONFIGS = {
    8192: [60, 40, 40, 60],
    16384: [60, 40, 40, 40, 40, 60],
}
SCALE_BITS = 40


def payload_sizes():
    comm = pd.read_csv(os.path.join(R, "communication.csv"))
    out = []
    for _, row in comm.iterrows():
        p = int(row["params_shared_per_round"])
        if p > 0:
            out.append((str(row["method"]), p))
    return sorted(out, key=lambda t: t[1])


def bench(poly_n, coeff_bits, params, rng):
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_n,
                     coeff_mod_bit_sizes=coeff_bits)
    ctx.global_scale = 2 ** SCALE_BITS
    enc_ms, add_ms, pmult_ms, dec_ms, ct_kb, errs = [], [], [], [], [], []
    for _ in range(REPS):
        # SGD-update-scaled client vectors (weight deltas are O(lr * grad))
        vecs = [rng.normal(0.0, 0.05, params) for _ in range(K)]
        t0 = time.perf_counter()
        cts = [ts.ckks_vector(ctx, v.tolist()) for v in vecs]
        enc_ms.append(1000.0 * (time.perf_counter() - t0) / K)
        ct_kb.append(len(cts[0].serialize()) / 1024.0)
        # weighted average, exactly the server's homomorphic computation
        t0 = time.perf_counter()
        weighted = [c * float(w) for c, w in zip(cts, WEIGHTS)]
        t1 = time.perf_counter()
        acc = weighted[0]
        for c in weighted[1:]:
            acc = acc + c
        t2 = time.perf_counter()
        pmult_ms.append(1000.0 * (t1 - t0) / K)
        add_ms.append(1000.0 * (t2 - t1) / (K - 1))
        t0 = time.perf_counter()
        dec = np.array(acc.decrypt())
        dec_ms.append(1000.0 * (time.perf_counter() - t0))
        plain = sum(w * v for w, v in zip(WEIGHTS, vecs))
        errs.append(float(np.max(np.abs(dec[:params] - plain))))
    return {
        "poly_n": poly_n, "slots": poly_n // 2,
        "coeff_mod_bits": "-".join(str(b) for b in coeff_bits),
        "scale_bits": SCALE_BITS, "reps": REPS,
        "payload_params": params,
        "ciphertexts_per_message": int(np.ceil(params / (poly_n / 2))),
        "ct_kb_mean": float(np.mean(ct_kb)),
        "ct_kb_std": float(np.std(ct_kb)),
        "enc_ms_mean": float(np.mean(enc_ms)),
        "enc_ms_std": float(np.std(enc_ms)),
        "add_ms_mean": float(np.mean(add_ms)),
        "add_ms_std": float(np.std(add_ms)),
        "pmult_ms_mean": float(np.mean(pmult_ms)),
        "pmult_ms_std": float(np.std(pmult_ms)),
        "dec_ms_mean": float(np.mean(dec_ms)),
        "dec_ms_std": float(np.std(dec_ms)),
        "wavg_max_abs_err": float(np.max(errs)),
    }


def main():
    done = set()
    rows = []
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        rows = old.to_dict("records")
        done = {(int(r["poly_n"]), int(r["payload_params"])) for r in rows}
    sizes = payload_sizes()
    for poly_n, coeff_bits in CONFIGS.items():
        for method, params in sizes:
            if (poly_n, params) in done:
                print("skip N=%d params=%d (done)" % (poly_n, params))
                continue
            rng = np.random.default_rng(7000 + poly_n + params)
            row = {"method": method}
            row.update(bench(poly_n, coeff_bits, params, rng))
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT, index=False)  # flush per config
            print("N=%d %s params=%d: ct %.1f KB, enc %.2f ms, dec %.2f ms,"
                  " err %.2e" % (poly_n, method, params, row["ct_kb_mean"],
                                 row["enc_ms_mean"], row["dec_ms_mean"],
                                 row["wavg_max_abs_err"]))
    print("done: %s" % OUT)


if __name__ == "__main__":
    main()
