"""Generate gen_results.tex from results/*.csv so every number in the paper
is read from measured, logged data. Do not edit gen_results.tex by hand."""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

acc = pd.read_csv(os.path.join(R, "accuracy_summary.csv"))
leak = pd.read_csv(os.path.join(R, "leakage_summary.csv"))
upd = pd.read_csv(os.path.join(R, "update_leakage_summary.csv"))
comm = pd.read_csv(os.path.join(R, "communication.csv"))
meta = json.load(open(os.path.join(R, "meta.json")))

# accuracy_summary schema: method, local_test_acc_mean/std, global_test_acc_mean/std
a = {r["method"]: r for _, r in acc.iterrows()}
c = {r["method"]: int(r["params_shared_per_round"]) for _, r in comm.iterrows()}
l = {r["exposure"]: r for _, r in leak.iterrows()}
u = {r["method"]: (r["r2_mean"], r["r2_std"]) for _, r in upd.iterrows()}

def pct(x):
    return "%.1f" % (100.0 * x)

def acc_cell(row, which):
    return "%s\\std{%s}" % (pct(row[which + "_mean"]), pct(row[which + "_std"]))

def auc(m, s):
    return "%.2f\\std{%.2f}" % (m, s)

LABEL = {
    "local": "Local only (no sharing)",
    "splitml": "\\splitml-style (input-side layer $W_1,b_1$)",
    "mergeml": "\\mergeml-style (output-side head $W_3,b_3$)",
    "fedavg": "FedAvg (all layers)",
}
ORDER = ["local", "splitml", "mergeml", "fedavg"]

rows = []
for m in ORDER:
    rows.append("%s & %s & %s & %d \\\\" % (
        LABEL[m], acc_cell(a[m], "local_test_acc"),
        acc_cell(a[m], "global_test_acc"), c[m]))
accuracy_table = (
    "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
    "Sharing strategy & Local-test acc.\\ (\\%) & Global-test acc.\\ (\\%)"
    " & Params/round \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}"
)

comm_rows = []
for m in ["splitml", "mergeml", "fedavg"]:
    frac = 100.0 * c[m] / c["fedavg"]
    comm_rows.append("%s & %d & %.1f\\%% \\\\" % (LABEL[m], c[m], frac))
comm_table = (
    "\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
    "Strategy & Parameters shared per round & Share of full model \\\\\n"
    "\\midrule\n" + "\n".join(comm_rows) + "\n\\bottomrule\n\\end{tabular}"
)

sp = l["splitml_h1"]
mg = l["mergeml_logits"]
leak_table = (
    "\\begin{tabular}{@{}lcc@{}}\n\\toprule\n"
    " & Attribute probe & Label-mixture recovery \\\\\n"
    "Shared slice (exposure) & from interface (AUC) & from round update ($R^2$) \\\\\n"
    "\\midrule\n"
    "\\splitml-style: input side ($h_1(x)$, $\\Delta W_1{,}\\Delta b_1$) & "
    + auc(sp["feature_probe_auc_mean"], sp["feature_probe_auc_std"]) + " & "
    + auc(u["splitml"][0], u["splitml"][1]) + " \\\\\n"
    "\\mergeml-style: output side ($z(x)$, $\\Delta W_3{,}\\Delta b_3$) & "
    + auc(mg["feature_probe_auc_mean"], mg["feature_probe_auc_std"]) + " & "
    + auc(u["mergeml"][0], u["mergeml"][1]) + " \\\\\n"
    "\\bottomrule\n\\end{tabular}"
)

# ---------------------------------------------------------------------------
# CKKS payload microbenchmark (results/ckks_payload.csv from ckks_payload.py)
# ---------------------------------------------------------------------------
pay = pd.read_csv(os.path.join(R, "ckks_payload.csv"))
PAYLABEL = {
    "mergeml": "head ($W_3,b_3$)",
    "splitml": "input layer ($W_1,b_1$)",
    "fedavg": "full model",
}

def sci(x):
    m, e = ("%.1e" % x).split("e")
    return "$%s\\times10^{%d}$" % (m, int(e))

pay_rows = []
for n in [8192, 16384]:
    for m in ["mergeml", "splitml", "fedavg"]:
        r = pay[(pay["poly_n"] == n) & (pay["method"] == m)].iloc[0]
        pay_rows.append(
            "%d & %s & %d & %d & %.1f & %.1f\\std{%.1f} & %.2f & %.2f & "
            "%.1f\\std{%.1f} & %s \\\\" % (
                n, PAYLABEL[m], int(r["payload_params"]),
                int(r["ciphertexts_per_message"]), r["ct_kb_mean"],
                r["enc_ms_mean"], r["enc_ms_std"], r["add_ms_mean"],
                r["pmult_ms_mean"], r["dec_ms_mean"], r["dec_ms_std"],
                sci(r["wavg_max_abs_err"])))
    if n == 8192:
        pay_rows.append("\\midrule")
payload_table = (
    "\\begin{tabular}{@{}rlrrrrrrrl@{}}\n\\toprule\n"
    "$N$ & Payload & Params & Cts & Size (KB) & Enc (ms) & Add (ms) & "
    "PMult (ms) & Dec (ms) & Max err \\\\\n\\midrule\n"
    + "\n".join(pay_rows)
    + "\n\\bottomrule\n\\end{tabular}"
)

p8 = pay[pay["poly_n"] == 8192]
p16 = pay[pay["poly_n"] == 16384]
agg8 = 3 * p8["pmult_ms_mean"].mean() + 2 * p8["add_ms_mean"].mean()
agg16 = 3 * p16["pmult_ms_mean"].mean() + 2 * p16["add_ms_mean"].mean()

# ---------------------------------------------------------------------------
# Per-seed accuracy table for the appendix (results/accuracy_raw.csv)
# ---------------------------------------------------------------------------
raw = pd.read_csv(os.path.join(R, "accuracy_raw.csv"))
seed_rows = []
for m in ORDER:
    for s in sorted(raw["seed"].unique()):
        g = raw[(raw["method"] == m) & (raw["seed"] == s)]
        seed_rows.append(
            "%s & %d & %s\\std{%s} & %s\\std{%s} \\\\" % (
                LABEL[m] if s == 0 else "", int(s),
                pct(g["local_test_acc"].mean()), pct(g["local_test_acc"].std()),
                pct(g["global_test_acc"].mean()), pct(g["global_test_acc"].std())))
    if m != ORDER[-1]:
        seed_rows.append("\\midrule")
perseed_table = (
    "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
    "Sharing strategy & Seed & Local-test acc.\\ (\\%) & "
    "Global-test acc.\\ (\\%) \\\\\n\\midrule\n"
    + "\n".join(seed_rows)
    + "\n\\bottomrule\n\\end{tabular}"
)

s0 = (raw[(raw["method"] == "local") & (raw["seed"] == 0)]
      .sort_values("client"))
seedzero_sizes = ", ".join(str(int(v)) for v in s0["n_train"][:-1]) \
    + ", and " + str(int(s0["n_train"].iloc[-1]))
seedzero_rates = ", ".join("%.2f" % v for v in s0["bad_rate"][:-1]) \
    + ", and " + ("%.2f" % s0["bad_rate"].iloc[-1])

gap_global = 100.0 * (a["fedavg"]["global_test_acc_mean"]
                      - a["mergeml"]["global_test_acc_mean"])
pers_gain = 100.0 * (a["mergeml"]["local_test_acc_mean"]
                     - a["fedavg"]["local_test_acc_mean"])

# ---------------------------------------------------------------------------
# Paired significance tests over the client-seed pairs (accuracy_raw.csv).
# scipy is pulled in transitively by scikit-learn, already a dependency.
# ---------------------------------------------------------------------------
from scipy import stats as _st

def _paired_stats(metric, m_a, m_b):
    piv = raw.pivot_table(index=["seed", "client"], columns="method",
                          values=metric)
    d = (piv[m_a] - piv[m_b]).dropna().values
    n = len(d)
    p = float(_st.ttest_1samp(d, 0.0).pvalue)
    half = float(_st.t.ppf(0.975, n - 1) * d.std(ddof=1) / (n ** 0.5)) * 100.0
    return p, half, n

def _pfmt(p):
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return "%.3f" % p
    return "%.2f" % p

p_mf_loc, half_mf_loc, n_pairs = _paired_stats("local_test_acc", "mergeml", "fedavg")
p_fm_glob, half_fm_glob, _ = _paired_stats("global_test_acc", "fedavg", "mergeml")
p_sm_loc, _, _ = _paired_stats("local_test_acc", "splitml", "mergeml")
p_sm_glob, _, _ = _paired_stats("global_test_acc", "splitml", "mergeml")

macros = {
    "inputdim": str(meta["input_dim"]),
    "accuracytable": accuracy_table,
    "commtable": comm_table,
    "leakagetable": leak_table,
    "acclocalloc": pct(a["local"]["local_test_acc_mean"]),
    "acclocalglob": pct(a["local"]["global_test_acc_mean"]),
    "accsplitloc": pct(a["splitml"]["local_test_acc_mean"]),
    "accsplitglob": pct(a["splitml"]["global_test_acc_mean"]),
    "accmergeloc": pct(a["mergeml"]["local_test_acc_mean"]),
    "accmergeglob": pct(a["mergeml"]["global_test_acc_mean"]),
    "accfedavgloc": pct(a["fedavg"]["local_test_acc_mean"]),
    "accfedavgglob": pct(a["fedavg"]["global_test_acc_mean"]),
    "accgapmergefedavg": "%.1f" % abs(gap_global),
    "accpersgain": "%.1f" % pers_gain,
    "npairs": str(n_pairs),
    "pmergefedavgloc": _pfmt(p_mf_loc),
    "pfedavgmergeglob": _pfmt(p_fm_glob),
    "psplitmergeloc": _pfmt(p_sm_loc),
    "psplitmergeglob": _pfmt(p_sm_glob),
    "persgainhalf": "%.1f" % half_mf_loc,
    "globalgaphalf": "%.1f" % half_fm_glob,
    "commheadparams": str(c["mergeml"]),
    "commfedavgparams": str(c["fedavg"]),
    "commratio": "%.0f" % (c["fedavg"] / float(c["mergeml"])),
    "leakfeatsplit": "%.2f" % sp["feature_probe_auc_mean"],
    "leakfeatmerge": "%.2f" % mg["feature_probe_auc_mean"],
    # Nonlinear MLP attribute-probe AUC (present only after experiment.py is
    # rerun with the MLP probe; harmless to omit otherwise).
    **({"leakfeatsplitmlp": "%.2f" % sp["feature_probe_auc_mlp_mean"],
        "leakfeatmergemlp": "%.2f" % mg["feature_probe_auc_mlp_mean"]}
       if "feature_probe_auc_mlp_mean" in sp.index else {}),
    "leaklabsplit": "%.2f" % sp["label_probe_auc_mean"],
    "leaklabmerge": "%.2f" % mg["label_probe_auc_mean"],
    "leakupdsplit": "%.2f" % u["splitml"][0],
    "leakupdmerge": "%.2f" % u["mergeml"][0],
    # CKKS payload microbenchmark macros (all from results/ckks_payload.csv)
    "payloadtable": payload_table,
    "perseedtable": perseed_table,
    "ctkbeight": "%.0f" % p8["ct_kb_mean"].mean(),
    "ctkbsixteen": "%.0f" % p16["ct_kb_mean"].mean(),
    "skroundkbeight": "%.0f" % (2 * p8["ct_kb_mean"].mean()),
    "mkroundkbeight": "%.0f" % (4 * p8["ct_kb_mean"].mean()),
    "encmseight": "%.1f" % p8["enc_ms_mean"].mean(),
    "encmssixteen": "%.1f" % p16["enc_ms_mean"].mean(),
    "decmseight": "%.1f" % p8["dec_ms_mean"].mean(),
    "aggmseight": "%.1f" % agg8,
    "aggmssixteen": "%.1f" % agg16,
    "payloaderreight": sci(p8["wavg_max_abs_err"].max()),
    "payloaderrsixteen": sci(p16["wavg_max_abs_err"].max()),
    "slotseight": "%d" % (8192 // 2),
    "slotssixteen": "%d" % (16384 // 2),
    "seedzerosizes": seedzero_sizes,
    "seedzerobadrates": seedzero_rates,
}


# ---------------------------------------------------------------------------
# Schema-heterogeneity experiment (results/schema_heterogeneous_raw.csv from
# experiment_schema.py). Guarded: absent file leaves these macros undefined.
# ---------------------------------------------------------------------------
_schema_macros = {}
_sp = os.path.join(R, "schema_heterogeneous_raw.csv")
if os.path.exists(_sp):
    _sr = pd.read_csv(_sp)
    _LBL = {"local": "Local only (no sharing)",
            "mergeml": "\\mergeml-style (output-side head)",
            "splitml_pad": "\\splitml-style (input side, union-schema padded)",
            "fedavg_pad": "FedAvg (all layers, union-schema padded)"}
    _ALIGN = {"local": "no", "mergeml": "no", "splitml_pad": "yes",
              "fedavg_pad": "yes"}
    _rows = []
    for _m in ["local", "mergeml", "splitml_pad", "fedavg_pad"]:
        _g = _sr[_sr["method"] == _m]
        _rows.append("%s & %s\\std{%s} & %s\\std{%s} & %s \\\\" % (
            _LBL[_m], pct(_g["local_test_acc"].mean()),
            pct(_g["local_test_acc"].std()), pct(_g["global_test_acc"].mean()),
            pct(_g["global_test_acc"].std()), _ALIGN[_m]))
    _schema_macros["schematable"] = (
        "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
        "Strategy & Local-test acc.\\ (\\%) & Global-test acc.\\ (\\%) & "
        "Schema alignment \\\\\n\\midrule\n" + "\n".join(_rows)
        + "\n\\bottomrule\n\\end{tabular}")

    def _sp_pair(metric, a, b):
        _p = _sr.pivot_table(index=["seed", "client"], columns="method",
                             values=metric)
        _d = (_p[a] - _p[b]).dropna().values
        return float(_st.ttest_1samp(_d, 0.0).pvalue)
    for _k, _m in [("loc", "local_test_acc"), ("glob", "global_test_acc")]:
        for _n, _a, _b in [("mergesplit", "mergeml", "splitml_pad"),
                           ("mergelocal", "mergeml", "local"),
                           ("mergefedavg", "mergeml", "fedavg_pad")]:
            _schema_macros["pschema" + _n + _k] = _pfmt(_sp_pair(_m, _a, _b))
    for _n, _m in [("merge", "mergeml"), ("split", "splitml_pad"),
                   ("local", "local"), ("fedavg", "fedavg_pad")]:
        _g = _sr[_sr["method"] == _m]
        _schema_macros["schema" + _n + "loc"] = pct(_g["local_test_acc"].mean())
        _schema_macros["schema" + _n + "glob"] = pct(_g["global_test_acc"].mean())
    _schema_macros["schemadims"] = ", ".join(
        str(int(v)) for v in sorted(_sr[_sr.method == "mergeml"]
                                    .drop_duplicates("client")["schema_size"]))

macros.update(_schema_macros)


# ---------------------------------------------------------------------------
# Stronger attacks (attacks_stronger.py) and encrypted inference
# (experiment_inference.py). Guarded: absent CSVs simply omit these macros.
# ---------------------------------------------------------------------------
_extra = {}
_ap = os.path.join(R, "attacks_stronger.csv")
if os.path.exists(_ap):
    _a = pd.read_csv(_ap).set_index("exposure")
    def _auc2(v): return "%.2f" % v
    for _key, _ex in [("split", "splitml_h1"), ("merge", "mergeml_logits")]:
        _extra["atkinv" + _key] = _auc2(_a.loc[_ex, "inversion_sens_auc_mean"])
        _extra["atkrecon" + _key] = "%.3f" % _a.loc[_ex, "inversion_recon_r2_mean"]
        _extra["atkmiayeom" + _key] = _auc2(_a.loc[_ex, "mia_yeom_auc_mean"])
        _extra["atkmialearn" + _key] = _auc2(_a.loc[_ex, "mia_learned_auc_mean"])

_ia = os.path.join(R, "inference_accuracy.csv")
if os.path.exists(_ia):
    _i = pd.read_csv(_ia)
    _d2 = _i[_i["degree"] == 2].iloc[0]
    _extra["infaucdrop"] = "%.3f" % abs(_d2["auc_drop_paired_mean"])
    _extra["infaucdropsd"] = "%.3f" % _d2["auc_drop_paired_std"]
    _extra["infdepthreq"] = "%d" % int(_d2["mult_depth_required"])
    _extra["infdomviol"] = "%d" % int(_d2["test_domain_violations"])

_ir = os.path.join(R, "inference_runtime.csv")
if os.path.exists(_ir):
    _r = pd.read_csv(_ir)
    _tr = _r[_r["poly_n"] == 8192].iloc[0]
    _extra["inftrainlevels"] = "%d" % int(_tr["usable_levels"])
    _ok = _r[(_r["depth_sufficient"] == 1) & (_r["poly_n"] == 16384)]
    if len(_ok):
        _o = _ok.iloc[0]
        _extra["infqueryms"] = "%.1f" % _o["query_ms_total"]
        _extra["infctkb"] = "{:,}".format(int(round(_o["ct_kb"]))).replace(",", "{,}")
        _extra["infpolyn"] = "{:,}".format(int(_o["poly_n"])).replace(",", "{,}")
    _deep = _r[_r["poly_n"] == 32768]
    if len(_deep):
        _extra["infdeepsec"] = "%.2f" % (_deep.iloc[0]["query_ms_total"] / 1000.0)

macros.update(_extra)

out = ["% AUTO-GENERATED by make_tables.py from results/*.csv. Do not edit."]
for k, v in macros.items():
    out.append("\\newcommand{\\%s}{%s}" % (k, v))
with open(os.path.join(HERE, "gen_results.tex"), "w") as f:
    f.write("\n".join(out) + "\n")
print("wrote gen_results.tex")
print("global gap fedavg-mergeml: %.2f pts; personalization gain: %.2f pts"
      % (gap_global, pers_gain))
