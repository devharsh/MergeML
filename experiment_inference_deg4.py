"""MergeML: degree-2 vs degree-4 encrypted query on THIS machine.

Measured on 2026-12-03 natively on the MacBook Pro (MacBookPro15,2, Intel Core i5-8279U)
that produced the paper's degree-2 figure, with TenSEAL 0.3.16 under Python 3.13:

    python3.13 -m venv /tmp/mergeml_bench
    /tmp/mergeml_bench/bin/pip install tenseal==0.3.16 numpy
    /tmp/mergeml_bench/bin/python experiment_inference_deg4.py

Results: results/inference_deg4_same_hw.csv.

Circuit, as in experiment_inference.py part_b: encrypt, then for each of the two
extractor layers (61 -> 16 -> 8) a plaintext-weight matvec and an activation, then
decrypt. Degree 2: h*h (1 level). Degree 4: s=h*h; s*s (2 levels).
The compared circuits are interleaved and the median per-query time is reported.
Takes about 2 minutes.
"""
import os, platform, subprocess, time, sys
import numpy as np
import tenseal as ts

REPS_SMALL = int(os.environ.get("REPS_SMALL", 20))
REPS_BIG = int(os.environ.get("REPS_BIG", 10))

rng = np.random.default_rng(0)
W1 = rng.normal(size=(61, 16)) / np.sqrt(61)
W2 = rng.normal(size=(16, 8)) / np.sqrt(16)
x = rng.normal(size=61)

def act2(h): return h * h
def act4(h):
    s = h * h
    return s * s

def make(n, chain):
    c = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=n, coeff_mod_bit_sizes=chain)
    c.global_scale = 2 ** 40
    c.generate_galois_keys(); c.generate_relin_keys()
    return c

def query(c, act):
    t0 = time.perf_counter()
    ct = ts.ckks_vector(c, x.tolist())
    h = act(ct.matmul(W1.tolist()))
    h = act(h.matmul(W2.tolist()))
    out = np.array(h.decrypt())
    return (time.perf_counter() - t0) * 1e3, out, len(ct.serialize()) / 1024

def ref(deg):
    p = x @ W1; p = p * p if deg == 2 else (p * p) ** 2
    p = p @ W2; return p * p if deg == 2 else (p * p) ** 2

def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t")
    except Exception:
        return platform.processor() or "unknown"

def model_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    except Exception:
        pass
    return platform.platform()

GROUPS = [
    ([(16384, [60] + [40] * 4 + [60], 2, act2), (16384, [60] + [40] * 6 + [60], 4, act4)], REPS_SMALL),
    ([(32768, [60] + [40] * 6 + [60], 2, act2), (32768, [60] + [40] * 6 + [60], 4, act4)], REPS_BIG),
]

rows = []
for cfgs, reps in GROUPS:
    ctxs = [make(n, ch) for n, ch, _, _ in cfgs]
    times = [[] for _ in cfgs]; info = [None] * len(cfgs)
    for _ in range(reps):
        for i, (n, ch, deg, act) in enumerate(cfgs):
            t, out, kb = query(ctxs[i], act); times[i].append(t)
            if info[i] is None:
                p = ref(deg); info[i] = (kb, float(np.max(np.abs(out[:8] - p)) / np.max(np.abs(p))))
    for i, (n, ch, deg, act) in enumerate(cfgs):
        rows.append((n, len(ch) - 2, deg, reps, info[i][0], float(np.median(times[i])),
                     float(np.min(times[i])), float(np.max(times[i])), info[i][1]))

try:
    make(16384, [60] + [40] * 8 + [60]); deg6 = "accepted"
except Exception:
    deg6 = "rejected"

print("\nRESULTS")
print(f"machine: {model_name()} | cpu: {cpu_name()} | cores: {os.cpu_count()} | "
      f"python {platform.python_version()} | tenseal {ts.__version__}")
print("N,levels,degree,reps,ct_kb,median_ms,min_ms,max_ms,rel_err")
for r in rows:
    print(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.1f},{r[5]:.1f},{r[6]:.1f},{r[7]:.1f},{r[8]:.1e}")
d2, d4, b2 = rows[0][5], rows[1][5], rows[2][5]
print(f"degree 4 / degree 2 at N=16384: latency x{d4/d2:.2f}, ciphertext x{rows[1][4]/rows[0][4]:.2f}")
print(f"degree 2 at N=32768 / N=16384: latency x{b2/d2:.2f}")
print(f"8-level (degree-6) chain at N=16384: {deg6}")
