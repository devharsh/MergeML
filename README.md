# MergeML

Code and measured results for the paper:

> Devharsh Trivedi. MergeML: Privacy-Preserving Federation of Decision Layers over Private Feature Extractors with Single-Key and Multi-key CKKS (Short Paper). In *Cyber Security, Cryptology, and Machine Learning* (CSCML 2026), Lecture Notes in Computer Science, vol. 17167, pp. 386-397. Springer, 2026. https://doi.org/10.1007/978-3-032-42447-1_26

MergeML lets clients keep their own input-side feature extractors private and federate only the shared output-side decision layer, encrypted with single-key or multi-key CKKS. It is the dual of SplitML ([Trivedi, Boudguiga, Kaaniche and Triandopoulos, Electronics 15(2):267, 2026](https://doi.org/10.3390/electronics15020267); code at https://github.com/devharsh/SplitML), which shares the input side instead.

## Contents

| Script | What it runs | Writes |
|---|---|---|
| `experiment.py` | Accuracy of local-only, MergeML-style (output head shared), SplitML-style (input layer shared) and FedAvg training with 3 non-IID clients over 5 seeds; attribute and label probes on each exposed interface; update leakage | `results/accuracy_*.csv`, `results/leakage_*.csv`, `results/update_leakage_*.csv`, `results/communication.csv`, `results/meta.json` |
| `experiment.py --trace` | Per-round accuracy for seed 0 | `results/convergence_trace.csv` |
| `experiment_schema.py` | Federation of clients that hold different feature sets | `results/schema_heterogeneous*.csv` |
| `attacks_stronger.py` | Stronger attacks on the exposed interfaces: MLP probe, optimization-based feature inversion, membership inference | `results/attacks_stronger*.csv` |
| `ckks_payload.py` | CKKS cost of encrypting and aggregating each round's payload at N = 8,192 and 16,384 (TenSEAL) | `results/ckks_payload.csv` |
| `experiment_inference.py` | Encrypted collaborative inference. Part A: accuracy cost of polynomial activations (no CKKS). Part B: encrypted query latency and ciphertext size (TenSEAL) | `results/inference_accuracy.csv`, `results/inference_runtime.csv` |
| `experiment_inference_deg4.py` | Degree-2 vs degree-4 encrypted query timed in one interleaved run on the same machine | `results/inference_deg4_same_hw.csv` |
| `make_tables.py` | LaTeX tables and macros built only from `results/*.csv` | `gen_results.tex` |
| `make_figures.py` | Convergence figure | `figs/convergence_trace.pdf` |

`figs/` also holds the protocol diagrams (single-key training, multi-key training, encrypted inference, schema heterogeneity) as PDF and as editable draw.io sources.

## Setup

Python 3.13 is recommended, because TenSEAL 0.3.16 publishes wheels for it.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The data is the Statlog German Credit dataset (UCI id 144, 1,000 rows). `experiment.py` downloads it on first run with `ucimlrepo`, falls back to OpenML `credit-g` if UCI is unreachable, and caches it as `results/german_cache.parquet`, which is not committed.

## Reproduce

```bash
python experiment.py                  # main accuracy and leakage results, about 10 s
python experiment.py --trace          # convergence trace
python experiment_schema.py
python attacks_stronger.py
python experiment_inference.py --no-ckks   # Part A only
python experiment_inference.py        # Parts A and B, needs TenSEAL, about 2 min
python experiment_inference_deg4.py   # about 2 min with the default repetitions
python ckks_payload.py                # skips configurations already in results/ckks_payload.csv
python make_tables.py
python make_figures.py
```

The training, probe, attack and Part A scripts are deterministic. On December 9, 2026, with the pinned versions in `requirements.txt` under Python 3.13 on Linux, rerunning them reproduced every committed CSV exactly or to within 1e-9.

CKKS timings depend on the machine. The committed timings were measured on a MacBook Pro (MacBookPro15,2, Intel Core i5-8279U, 4 cores, 8 GB), some natively under macOS and some in a Linux VM on the same laptop. Ciphertext sizes and numerical errors do not depend on the machine. To rerun `ckks_payload.py` from scratch, delete `results/ckks_payload.csv` first.

## Correction to the published paper

The published short paper says that a degree-4 polynomial activation needs ring dimension N = 32,768 and prices it at 2,354 ms and 2,831 KB per query. Those figures were measured with the degree-2 circuit at that ring. Degree 4 needs 6 levels, which fit at N = 16,384. `experiment_inference_deg4.py` times both circuits on the same laptop: at N = 16,384 the degree-4 query takes a median 1,003 ms and a 1,414 KB ciphertext, against 623 ms and 1,029 KB for degree 2. The larger ring is needed only from degree 6 on. The `label` column of `results/inference_runtime.csv` comes from an earlier run of `experiment_inference.py` and still carries the old wording; its measurements are unchanged.

## Citation

If you use this code, please cite the paper above. `CITATION.cff` has the same reference in machine-readable form.

## License

MIT. See `LICENSE`.
