"""R05 V2.1 §13 steps 1-2: Web prototype model selection on STORED predictions.

Authority: Human instruction of 2026-12-11 to execute the terms of docs/handoffs/DEC-EXP-018_DRAFT.md (O-1, O-2 waived).
Reads only the pinned allowlist A1-A10. No fit, no scoring, no booster, no holdout. POST-LOCKBOX EXPLORATORY.
`--smoke` runs every step with B = 200 and writes to a temporary directory outside the repository.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"  # must precede the numpy import

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402
from itertools import combinations, permutations, product  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import decision_analysis as DA  # noqa: E402
from credit_risk.evaluation import multimodel_diagnostics as D  # noqa: E402
from credit_risk.evaluation import web_selection as W  # noqa: E402
from credit_risk.models.v5_pit_remediation import CONFIRMED4, RECON, UNRESOLVED18  # noqa: E402
from run_task04_decision_analysis import PIPELINES, volume_metrics, volumes  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

LABEL = "POST-LOCKBOX EXPLORATORY"
AUTHORITY = "Human instruction 2026-12-11 executing DEC-EXP-018_DRAFT (O-1, O-2 waived)"
OUT = "reports/experiments/web_prototype_selection"
CANDIDATE = "docs/handoffs/cr_web_prototype_selection_candidate.json"
R05 = "docs/research/MODEL_SELECTION_REALIGNMENT_R05.md"
R05_SHA = "d99a9d9317489fa1876d33cf4686b0a43d31cd0d2a323ebf48b4ccdcdb6434df"
CODE_FILES = ["src/credit_risk/evaluation/web_selection.py", "scripts/experiments/run_web_prototype_selection.py"]
UNHASHED_CODE = ["tests/unit/test_web_selection.py"]  # restricted by path name: never read by this runner
TAX5 = ["has_tax_records", "tax_record_count", "tax_employer_pmt_mean", "tax_employer_pmt_max", "tax_employer_distinct_count"]
MODELS = W.M0
PAIRS = list(combinations(MODELS, 2))

_M = "models/challenger_v5/"
_P = _M + "pit_remediation/"
INPUTS: dict[str, tuple[str, str]] = {
    "A1": (_P + "B/predictions_train_stop.parquet", "decc7b6cf8af59292e5ab045aa29a819d785b96e541575a3e12fe1016bb1a5e7"),
    "A2": (_P + "B/predictions_validation.parquet", "df2a837cd8f7e311f20d9a5e2aeca2ef2657b252dc2da7816d6bc89014de6298"),
    "A3": (_P + "B_R/predictions_train_stop.parquet", "3787bf556c6c16734d5aab20a5eb0f80de62614b18d3fc0f50293d1b647d4955"),
    "A4": (_P + "B_R/predictions_validation.parquet", "e1bd33789b49cf8088b1794b0dc90bc32e73fdf82b882f4475984855ecf8f74b"),
    "A5": (_P + "C/predictions_train_stop.parquet", "2b12d03362a5e7db5a0e8d5d09f6e96e05374459f56bfaaaa21a227360575533"),
    "A6": (_P + "C/predictions_validation.parquet", "0e410b95178a5869bbf5befc126afed1d3815fefdee913fd3f4a864915a37d30"),
    "A7": ("kaggle_staging/data/y_validation_v2.parquet", "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6"),
    "A8": (_P + "features_validation_pit_recon.parquet", "73372e583f9529abf9fd3a6ccaaee9b656c3f92193a4b3880d096b6c22f0e8d6"),
    "A9.v5_features": (_M + "feature_list.json", "ad865b0d5396b869c3c55d856a64ee9871ede1a04e09f06f26cc621420e6be2d"),
    "A9.v5_vocab": (_M + "categorical_vocabulary_v2.json", "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1"),
    "A9.B.features": (_P + "B/feature_list.json", "87a3e74db474120764132cb2767499b50229e75d3a2ea19dee8820a2184fe0f3"),
    "A9.B_R.features": (_P + "B_R/feature_list.json", "4d26aee2651c52457e116ec0c82110340861f026a23ff3a82ec0201101091f06"),
    "A9.C.features": (_P + "C/feature_list.json", "8fab00b4b14b3dfbeb46432d5ac2078ade3a490b762266599bb2ad8bb8a6a843"),
    "A9.B.calibrator": (_P + "B/calibrator_params.json", "005fbfbb830719c66ad7ae55fda9130a4235d61bc1a8e4d9f7f617cba1c610c1"),
    "A9.B_R.calibrator": (_P + "B_R/calibrator_params.json", "8d2a121c378abf43716719c416d36efe7dcc708ab1f4573121e3b4d7bfd56f02"),
    "A9.C.calibrator": (_P + "C/calibrator_params.json", "f7153c89fe2fde8c6c93a8ae2f198136d85190659b6a2e3fac7c6e0d773e6b11"),
    "A9.B.config": (_P + "B/training_config.json", "7bf00f44e4152f462f2fcc8759b49faf011b42ed8c213a4013edf02d55263f3b"),
    "A9.B_R.config": (_P + "B_R/training_config.json", "e5dcc43f2f18401237abb35c1427b49026cc7047ddde88fe4eb210ad127be849"),
    "A9.C.config": (_P + "C/training_config.json", "ade3ab6a6c5d197feaa3117d6126dae9b0f77342b537d6d5bc6a875d8a2b9d5d"),
    "A9.B.model": (_P + "B/model.txt", "9bfdf79830cf1430193b277c90830ad61ea7082e02e9be7cf1448876b0b0b9ec"),
    "A9.B_R.model": (_P + "B_R/model.txt", "b5b5c90c99794254755897f5689709632da1b9af38dcf66e8ce79047bf62d3da"),
    "A9.C.model": (_P + "C/model.txt", "c03b746fd6a834041b6f5ea1148ef357f69ea142622ce77cb468fb01c141b463"),
    "A10.pairs": ("reports/experiments/task03b_ext_multimodel/tables/pairs_secondary.csv",
                  "300eaae87804e414919b8084b83f02c496f65902b5cd2e0454e75f6e30139085"),
    "A10.volume": ("reports/experiments/task04_decision_analysis/tables/ws6_equal_volume.csv",
                   "59b0b8700546583e00b149194602cf93f34604b3c661faf04e9960021d2113e7"),
}
PRED = {"B": ("A1", "A2"), "B_R": ("A3", "A4"), "C": ("A5", "A6")}


class Blocked(RuntimeError):
    pass


def path_of(key: str) -> Path:
    return ROOT / DA.guard_path(INPUTS[key][0])


def verify_inputs(stage: str) -> dict[str, str]:
    actual = {k: D.sha256_stream(path_of(k)) for k in INPUTS}
    bad = [k for k, h in actual.items() if h != INPUTS[k][1]]
    if bad:
        raise Blocked(f"BLOCKED: SHA-256 mismatch {stage}: {bad}")
    return actual


def read_json(key: str) -> Any:
    return json.loads(path_of(key).read_text(encoding="utf-8"))


def pandas_categorical(model: str) -> list:
    """Only the `pandas_categorical:` line is used; no booster is loaded."""
    with open(path_of(f"A9.{model}.model"), encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("pandas_categorical:"):
                return json.loads(line.split(":", 1)[1])
    raise Blocked(f"BLOCKED: no pandas_categorical line for {model}")


def load() -> dict[str, Any]:
    lab = pd.read_parquet(path_of("A7"), columns=["case_id", "target", "date_decision"])
    ids = lab["case_id"].to_numpy()
    if len(lab) != W.EXPECTED_ROWS[1] or lab["case_id"].duplicated().any():
        raise Blocked("BLOCKED: ROWCOUNT_MISMATCH in VALIDATION labels")
    data: dict[str, Any] = {"y": lab["target"].to_numpy(np.int64), "ids": ids, "ts": {}, "val": {},
                            "months": pd.to_datetime(lab["date_decision"]).dt.strftime("%Y-%m").to_numpy().astype(str)}
    for m, (ts_key, val_key) in PRED.items():
        ts = pd.read_parquet(path_of(ts_key), columns=["case_id", "calibrated_pd", "raw_pd"])
        val = pd.read_parquet(path_of(val_key), columns=["case_id", "raw_pd", "calibrated_pd"])
        if ts["case_id"].duplicated().any() or val["case_id"].duplicated().any() or set(val["case_id"]) != set(ids):
            raise Blocked(f"BLOCKED: ROWCOUNT_MISMATCH / case_id alignment for {m}")
        data["ts"][m] = ts
        data["val"][m] = val.set_index("case_id").loc[ids]
    return data


# ================================================================ C-1, C-2, C-3, C-4
def stability(data: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for m in MODELS:
        ts, val = data["ts"][m], data["val"][m]
        gate = W.psi_gate(ts["calibrated_pd"].to_numpy(), val["calibrated_pd"].to_numpy(), "calibrated_pd")
        raw, _ = W.psi_score(ts["raw_pd"].to_numpy(), val["raw_pd"].to_numpy())
        gate.update(raw_psi=raw, raw_status=W.psi_status(raw), PSI_COLUMN_SENSITIVE=W.psi_column_sensitive(gate["status"], W.psi_status(raw)))
        out[m] = {"psi": gate, "monthly": W.monthly_gate(data["y"], val["calibrated_pd"].to_numpy(), data["months"])}
    return out


def rank_and_parity(data: dict[str, Any]) -> tuple[dict, dict, dict]:
    y, delong = data["y"], {}
    for a, b in PAIRS:
        d = D.delong_pair(y, data["val"][a]["calibrated_pd"].to_numpy(), data["val"][b]["calibrated_pd"].to_numpy())
        if not d["helper_precision_ok"]:
            raise Blocked(f"BLOCKED: DeLong helper precision {a},{b}")
        delong[a, b], delong[b, a] = (d["delta_auc_internal"], d["se"]), (-d["delta_auc_internal"], d["se"])
    table = pd.read_csv(path_of("A10.pairs"))
    parity = []
    for pair_id, a, b in (("S2", "B_R", "B"), ("S3", "C", "B_R")):
        row = table[(table["pair"] == pair_id) & (table["metric"] == "delta_auc")].iloc[0]
        diff, se = delong[a, b]
        parity.append({"pair": f"{a} - {b}", "delta": diff, "published_delta": float(row["delta"]), "se": se,
                       "published_se": float(row["se_helper_6dp"]),
                       "ok": bool(abs(diff - row["delta"]) <= D.DELONG_PUBLISHED_TOL and abs(se - row["se_helper_6dp"]) <= 1e-12)})
    alpha = W.alpha_levels()["alpha_prime"]
    classes = {f"{a}|{b}": W.cell_class(W.delong_cell(*delong[a, b], alpha), W.DELTA["RANK"]) for a, b in delong}
    expected = {"B_R|B": "NI", "B|B_R": "NI", "C|B_R": "INFERIOR", "B_R|C": "NI", "B|C": "NI", "C|B": "INFERIOR"}  # R05 §5.7
    return delong, {"rows": parity, "classes": classes, "classes_match_r05": classes == expected,
                    "ok": all(r["ok"] for r in parity) and classes == expected}, {
        m: float(D.roc_auc_score(y, data["val"][m]["calibrated_pd"])) for m in MODELS}


def volume_parity(data: dict[str, Any]) -> dict[str, Any]:
    n = len(data["y"])
    _, d_cnt, r_cnt = volumes(n)[1]
    table = pd.read_csv(path_of("A10.volume"))
    rows = []
    for m in MODELS:
        actions, tied = DA.equal_volume_actions(data["val"][m]["calibrated_pd"].to_numpy(), data["ids"], d_cnt, r_cnt)
        bad = float(data["y"][actions == DA.APPROVE].mean())
        published = float(table[(table["model_id"] == m) & (table["policy"] == "review_0.20")]["bad_rate_approved"].iloc[0])
        rows.append({"model": m, "bad_rate_approved": bad, "published": published, "abs_diff": abs(bad - published), "n_tied_split": tied})
    return {"n": n, "decline": d_cnt, "review": r_cnt, "approve": n - d_cnt - r_cnt, "rows": rows,
            "ok": all(r["abs_diff"] <= 1e-12 for r in rows)}


def static_web(data: dict[str, Any]) -> dict[str, Any]:
    served = set(read_json("A9.v5_features"))
    vocab = read_json("A9.v5_vocab")
    recon = pd.read_parquet(path_of("A8"), columns=["case_id", RECON])
    coverage = W.coverage_check(recon["case_id"].to_numpy(), recon[RECON].to_numpy(), data["ids"])
    models = {}
    for m in MODELS:
        feats = read_json(f"A9.{m}.features")
        outside = [f for f in feats if f not in served]
        s4 = set(outside) <= {RECON} and (RECON not in feats or coverage["pass"])
        s5 = W.vocab_check(feats, pandas_categorical(m), vocab)
        effort = "FEASIBLE_WITH_ADAPTER" if s4 and s5["mapped"] else "INCOMPATIBLE"  # R05 §8.1: no candidate is AS_IS
        models[m] = {"n_features": len(feats), "not_in_served_gold": outside, "s4_sources_available": s4, "s5_vocab": s5, "effort": effort,
                     "confirmed4": sorted(set(feats) & set(CONFIRMED4)), "unresolved": len(set(feats) & set(UNRESOLVED18)),
                     "tax": len(set(feats) & set(TAX5))}
    return {"recon_coverage": coverage, "models": models}


def candidates(data: dict[str, Any], stab: dict[str, Any], web: dict[str, Any]) -> dict[str, Any]:
    registry = {p[0]: p for p in PIPELINES}  # R03 §D.1 attributes copied by TASK 04: [7] = verification level, [10] = note
    out = {}
    for m in MODELS:
        info = web["models"][m]
        calibrator = read_json(f"A9.{m}.calibrator")
        clipped = sum(D.clip_counts(data["val"][m]["calibrated_pd"].to_numpy()))
        gates = {
            "H-DATA-1": "FAIL" if info["confirmed4"] else "PASS",
            "H-DATA-2": "PASS",  # D-1 = P1: keep and disclose
            "H-DATA-3": "FAIL" if "POST-PROBE" in registry[m][10] else "PASS",
            "H-RANK-V": "PASS" if registry[m][7] == "VERIFIED" else "FAIL",
            # fit split and clipping re-checked here; the comparison against `naive` is inherited from TASK 05 SP-3
            "H-PROB": "PASS" if calibrator["fit_dataset"] == "TRAIN_STOP" and clipped == 0 else "FAIL",
            "H-STAB-1": stab[m]["psi"]["status"],
            "H-STAB-2": stab[m]["monthly"]["status"],
            "H-WEB-S": "FAIL" if info["effort"] == "INCOMPATIBLE" else "PASS",
        }
        out[m] = {"gates": gates, "unresolved": info["unresolved"], "tax": info["tax"], "n_features": info["n_features"], "effort": info["effort"]}
    return out


# ================================================================ bootstrap chains
def run_chains(data: dict[str, Any], vp: dict[str, Any], b: int, ram: PeakUss, t0: float) -> dict[str, Any]:
    common = dict(y=data["y"], scores={m: data["val"][m]["calibrated_pd"].to_numpy() for m in MODELS}, case_id=data["ids"],
                  months=data["months"], volume=(vp["decline"], vp["review"]), volume_metrics=volume_metrics)

    def guard() -> None:
        W.check_budget(time.monotonic() - t0, ram.gb)

    per_rep = {}
    for extra in (True, False):
        start = time.monotonic()
        W.bootstrap_draws(**common, n_boot=200, seed=W.SEED_MAIN, extra=extra)
        per_rep[extra] = (time.monotonic() - start) / 200
    projected = time.monotonic() - t0 + b * per_rep[True] + 5 * b * per_rep[False]  # main + doubling + 3 seeds + iid
    print(f"smoke B=200: {per_rep[True] * 1000:.1f} / {per_rep[False] * 1000:.1f} ms per replicate; projected {projected / 60:.1f} min, "
          f"USS {ram.gb:.2f} GB", flush=True)
    W.check_budget(projected, ram.gb)

    def chain(name: str, seed: int, **kw: Any) -> dict[str, Any]:
        start = time.monotonic()
        out = W.bootstrap_draws(**common, n_boot=b, seed=seed, progress=guard, **kw)
        guard()
        print(f"chain {name} (seed {seed}, B={b}) done in {(time.monotonic() - start) / 60:.1f} min; degenerate {out['degenerate']}", flush=True)
        return out

    chains = {"main": chain("main", W.SEED_MAIN, extra=True)}
    again = W.bootstrap_draws(**common, n_boot=50, seed=W.SEED_MAIN, extra=True)
    repro = all(np.array_equal(v, chains["main"]["draws"][m][k][:50]) for m in MODELS for k, v in again["draws"][m].items())

    rng, worst = np.random.default_rng(W.SEED_MAIN), 0.0  # fast ECE against the project's own function on real replicates
    groups, n = W.month_groups(data["months"]), len(data["y"])
    for i in range(5):
        idx = W.resample_indices(groups, n, rng, True)
        for m in MODELS:
            ref = D.ece_safe(data["y"][idx], D.clip_prob(common["scores"][m][idx]))
            worst = max(worst, abs(ref - chains["main"]["draws"][m]["ece"][i]))
    if not repro or worst > 1e-12:
        raise Blocked(f"BLOCKED: REPRO_B={repro}, fast ECE error {worst:.2e}")

    chains["double"] = chain("double", W.SEED_DOUBLE)
    for s in W.SEEDS_SA4:
        chains[f"seed{s}"] = chain(f"seed{s}", s)
    chains["iid"] = chain("iid", W.SEED_MAIN, stratified=False)
    chains["checks"] = {"REPRO_B_reproducibility_only": repro, "fast_ece_max_abs_error": worst, "projected_minutes": projected / 60}
    return chains


def merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {"B": a["B"] + b["B"], "point": a["point"],
            "draws": {m: {k: np.concatenate([a["draws"][m][k], b["draws"][m][k]]) for k in ("ece", "bad_rate")} for m in a["draws"]}}


# ================================================================ SA-1..SA-8
def short(res: dict[str, Any]) -> dict[str, Any]:
    return {"outcome": res["outcome"], "selected": res["selected"], "E": res["E"], "S": res["S"]}


def sensitivity(data: dict[str, Any], cands: dict[str, Any], bounds: dict, delong: dict, chains: dict, used: dict, base: dict) -> dict[str, Any]:
    levels = W.alpha_levels()
    label = W.label_of(base)

    def run(c: dict = cands, b: dict = bounds, delta: dict = W.DELTA, **kw: Any) -> dict[str, Any]:
        return W.select_web(c, b, delta, **kw)

    # SA-1
    one = []
    for f, factor in product(("RANK", "PROB", "BUS"), (0.5, 1.5)):
        one.append({"delta": f, "factor": factor, "value": W.DELTA[f] * factor, **short(run(delta={**W.DELTA, f: W.DELTA[f] * factor}))})
    grid = [{"rank_factor": a, "prob_factor": p, **short(run(delta={**W.DELTA, "RANK": W.DELTA["RANK"] * a, "PROB": W.DELTA["PROB"] * p}))}
            for a, p in product((0.5, 1.0, 1.5), repeat=2)]
    tipping = {}
    for f in ("RANK", "PROB", "BUS"):
        points = []
        for c in bounds[f].values():
            if f == "BUS":
                points += [c["low"], *c["mc_low"]]
            else:
                points += [-c["low"], -c["high"], *(-x for x in c["mc_low"]), *(-x for x in c["mc_high"])]
        low, high = W.tipping_interval(lambda x: W.label_of(run(delta={**W.DELTA, f: x})), points, W.DELTA[f])
        tipping[f] = {"nominal": W.DELTA[f], "label_holds_from": low, "label_holds_below": high}
    sa1 = {"one_at_a_time": one, "rank_x_prob_grid": grid, "tipping": tipping,
           "changed": any((r["outcome"], r["selected"]) != label for r in one + grid)}

    # SA-2
    k0, rows = len(MODELS), []
    for alpha, (rule, divisor) in product((0.05, 0.10), (("alpha/N_H", levels["N_H"]), ("alpha/K0", k0), ("alpha/(K0-1) [V1, rejected]", k0 - 1))):
        b = W.make_bounds(delong, used, alpha / divisor, W.alpha_levels(alpha)["alpha_nh"])
        rows.append({"alpha": alpha, "rule": rule, "alpha_prime": alpha / divisor, **short(run(b=b))})
    sa2 = {"rows": rows, "changed": any((r["outcome"], r["selected"]) != label for r in rows if "rejected" not in r["rule"])}

    # SA-3: report only
    main, sa3 = chains["main"], []
    for metric, sign in (("ap", 1), ("brier", -1), ("log_loss", -1), ("ece20", -1), ("ece_uniform", -1)):
        for m, j in PAIRS:
            cell = W.percentile_cell(sign * (main["point"][m][metric] - main["point"][j][metric]),
                                     sign * (main["draws"][m][metric] - main["draws"][j][metric]), levels["alpha_prime"])
            sa3.append({"proxy": metric, "pair": f"{m} vs {j}", "delta_hat": cell["delta_hat"], "low": cell["low"], "high": cell["high"]})

    # SA-4
    variants = {"iid": chains["iid"], "2B": merge(chains["main"], chains["double"]),
                **{f"seed{s}": chains[f"seed{s}"] for s in W.SEEDS_SA4}}
    rows, spread = [], {}
    all_bounds = {}
    for name, chain in variants.items():
        b = W.make_bounds(delong, chain, levels["alpha_prime"], levels["alpha_nh"])
        all_bounds[name] = b
        rows.append({"variant": name, "B": chain["B"], "mc_unstable_cells": W.mc_unstable(b), **short(run(b=b))})
    for f in ("PROB", "BUS"):
        for key in bounds[f]:
            lows = [all_bounds[f"seed{s}"][f][key]["low"] for s in W.SEEDS_SA4]
            highs = [all_bounds[f"seed{s}"][f][key]["high"] for s in W.SEEDS_SA4]
            spread[f"{f}:{key[0]}|{key[1]}"] = {"low_range": max(lows) - min(lows), "high_range": max(highs) - min(highs)}
    sa4 = {"rows": rows, "seed_chain_bound_spread": spread, "changed": any((r["outcome"], r["selected"]) != label for r in rows)}

    # SA-5
    def with_gates(gate: str, status: dict[str, str]) -> dict[str, Any]:
        c = {m: {**cands[m], "gates": {**cands[m]["gates"], gate: status[m]}} for m in MODELS}
        flipped = [m for m in MODELS if status[m] != cands[m]["gates"][gate]]
        return {"gate": gate, "status": status, "candidates_changing_gate": flipped, **short(run(c=c))}

    cal = {m: data["val"][m]["calibrated_pd"].to_numpy() for m in MODELS}
    psi20 = {m: W.psi_gate(data["ts"][m]["calibrated_pd"].to_numpy(), cal[m], "calibrated_pd", num_bins=20) for m in MODELS}
    rows = [{"variant": "PSI K=20", **with_gates("H-STAB-1", {m: psi20[m]["status"] for m in MODELS}), "values": {m: psi20[m]["psi"] for m in MODELS}}]
    for name, kw in (("T* gồm 2020-04", {"include_low_n": True}),
                     ("tau x0.5", {"tau": tuple(t * 0.5 for t in W.TAU_REL)}), ("tau x1.5", {"tau": tuple(t * 1.5 for t in W.TAU_REL)})):
        got = {m: W.monthly_gate(data["y"], cal[m], data["months"], **kw) for m in MODELS}
        rows.append({"variant": name, **with_gates("H-STAB-2", {m: got[m]["status"] for m in MODELS}), "values": {m: got[m]["r_max"] for m in MODELS}})
    sa5 = {"rows": rows, "changed": any((r["outcome"], r["selected"]) != label for r in rows)}

    # SA-6
    rows = []
    for stance, drop in (("P1", ()), ("P2", ("unresolved",)), ("P3", ("tax",)), ("P4", ("unresolved", "tax"))):
        c = {m: {**cands[m], "gates": {**cands[m]["gates"], "H-DATA-2": "FAIL" if any(cands[m][k] for k in drop) else "PASS"}} for m in MODELS}
        rows.append({"stance": stance, **short(run(c=c))})
    sa7 = [{"order": " > ".join(o), **short(run(order=o))} for o in permutations(W.TIE_ORDER)]
    return {"SA-1": sa1, "SA-2": sa2, "SA-3": sa3, "SA-4": sa4, "SA-5": sa5, "SA-6": rows,
            "SA-7": {"rows": sa7, "changed": any((r["outcome"], r["selected"]) != label for r in sa7)},
            "SA-8": {"invariant": W.permutation_invariant(cands, bounds)}}


# ================================================================ report
def table(head: list[str], rows: list[list[Any]]) -> list[str]:
    def cell(v: Any) -> str:
        return str(v).replace("|", "\\|")

    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(cell(v) for v in r) + " |" for r in rows), ""]


def f6(v: float | None) -> str:
    return "—" if v is None else f"{v:+.6f}"


def verdict(res: dict[str, Any]) -> str:
    return f"{res['outcome']}" + (f"({res['selected']})" if res["selected"] else "")


def acceptance(r: dict[str, Any]) -> list[list[str]]:
    levels, b = r["levels"], r["bounds"]
    levels_ok = all(c["alpha"] == levels["alpha_prime"] for f in W.FAMILIES for c in b[f].values()) and all(
        c["alpha"] == levels["alpha_nh"] for c in b["BUS"].values())
    ok = lambda x: "PASS" if x else "FAIL"
    psi_fields = all(s["psi"].get(k) is not None for s in r["stability"].values() for k in ("column", "quantile_method", "epsilon", "edges", "edges_sha256"))
    vp = r["volume_parity"]
    return [
        ["AC-F1.1", "WAIVED_BY_HUMAN", "M0, K0, N_H, α ghim trong code theo DEC-EXP-018 dự thảo; DEC không ghi vào DECISIONS.md"],
        ["AC-F1.2", ok(levels_ok), f"α′ = {levels['alpha_prime']:.7f} (RANK, PROB); α_NH = {levels['alpha_nh']:.7f} (BUS)"],
        ["AC-F1.3", "UNIT_TEST", "T-F1a, T-F1b trong tests/unit/test_web_selection.py"],
        ["AC-F1.4", ok(r["rank_parity"]["ok"]), "DeLong trực tiếp 3 cặp; khớp pairs_secondary.csv và phân lớp R05 §5.7"],
        ["AC-F2.1", "UNIT_TEST", "T-F2b; cổng chỉ nhận calibrated_pd"],
        ["AC-F2.2", ok(psi_fields), "cột, quantile linear, ε = 1e-4, biên, SHA-256 biên trong results.json"],
        ["AC-F2.3", "UNIT_TEST", "T-F2a, T-F2c"],
        ["AC-F3.1", ok((vp["decline"], vp["review"], vp["approve"]) == (7487, 45358, 173949)), f"d={vp['decline']}, r={vp['review']}, a={vp['approve']}"],
        ["AC-F3.2", ok(vp["ok"]), f"max |chênh| = {max(x['abs_diff'] for x in vp['rows']):.1e} (≤ 1e-12)"],
        ["AC-F3.3", "UNIT_TEST", "T-F3b"],
        ["AC-F4.1", "DEFERRED_TO_STEP_4", "guard NaN trong API; T-F4a, T-F4b"],
        ["AC-F4.2", ok(r["web"]["recon_coverage"]["pass"]), f"phủ {r['web']['recon_coverage']['covered']}/{r['web']['recon_coverage']['expected']}, "
                                                             f"NaN {r['web']['recon_coverage']['nan']}, trùng {r['web']['recon_coverage']['duplicates']}"],
        ["AC-F4.3", "UNIT_TEST", "T-F4d; phần T-F4a DEFERRED_TO_STEP_4"],
        ["AC-F5.1", ok(r["bootstrap"]["B"] == W.bootstrap_b(Fraction(5, 100) / levels["N_H"])), f"B = {r['bootstrap']['B']}"],
        ["AC-F5.2", ok(r["bootstrap"]["B_used"] == r["bootstrap"]["B"] * (2 if r["bootstrap"]["unstable_at_B"] else 1)), f"khoảng thống kê thứ tự cho mọi cận; ô bất ổn ở B: {len(r['bootstrap']['unstable_at_B'])}; "
                              f"B dùng cuối: {r['bootstrap']['B_used']}; còn INCONCLUSIVE_MC: {len(r['bootstrap']['unstable_final'])}"],
        ["AC-F5.3", ok(r["bootstrap"]["checks"]["REPRO_B_reproducibility_only"]), "REPRO_B chỉ là kiểm tái lập (bitwise 50 lượt đầu)"],
    ]


def report(r: dict[str, Any]) -> str:
    res, sa = r["selection"], r["sensitivity"]
    L = ["# Chọn mô hình cho Web UI prototype — kết quả R05 V2.1 bước 1–2", "",
         f"**{LABEL}.** `promotion: NONE`, `serving_change: NONE`, `policy_change: NONE`. Thẩm quyền: {AUTHORITY}.",
         "Không fit, không chấm điểm lại, không nạp booster, không đọc holdout. API vẫn phục vụ V5 + Platt.", "",
         "## 1. Kết quả", "", f"**`WEB_PROTOTYPE_MODEL` = `{r['WEB_PROTOTYPE_MODEL']}`** (kết cục `{res['outcome']}`).", "",
         f"- Qua cổng (E): {', '.join(res['E']) or '—'}. Tập không kém hơn (S): {', '.join(res['S']) or '—'}.",
         f"- Cờ bắt buộc công bố, cần Human xác nhận: {', '.join(r['flags']) or 'không có'}.",
         "- Nhãn khác không đổi: `BEST_EMPIRICAL_MODEL = ens_e10_gated_lr`; TASK 05 `SELECTED_PROTOTYPE_MODEL = NONE`; `PRODUCTION_ELIGIBLE_MODEL = NONE`.",
         "", "## 2. Cổng cứng", ""]
    L += table(["Cổng", *MODELS], [[g, *(r["candidates"][m]["gates"][g] for m in MODELS)] for g in W.GATES])
    L += ["H-PROB: split fit (`TRAIN_STOP`) và 0 giá trị bị clip được kiểm lại; phép so với `naive` kế thừa TASK 05 SP-3 "
          "(nhãn TRAIN_STOP nằm ngoài danh sách được đọc).", "", "## 3. Sáu ô STAB", "", "### 3.1. H-STAB-1 — PSI `calibrated_pd`, TRAIN_STOP → VALIDATION", ""]
    L += table(["Mô hình", "PSI", "Trạng thái", "PSI raw_pd (chẩn đoán)", "PSI_COLUMN_SENSITIVE", "SHA-256 biên"],
               [[m, f"{s['psi']:.6f}", s["status"], f"{s['raw_psi']:.6f}", s["PSI_COLUMN_SENSITIVE"], f"`{s['edges_sha256'][:16]}…`"]
                for m, s in ((m, r["stability"][m]["psi"]) for m in MODELS)])
    L += ["Phân vị nội suy `linear`, ε = 1e-4; danh sách biên đầy đủ trong `results.json`.", "",
          "### 3.2. H-STAB-2 — chênh lệch hiệu chỉnh theo tháng", ""]
    L += table(["Mô hình", "R* = max abs(r_t) trên T*", "Trạng thái", "D(m) = dải g_t", "T*"],
               [[m, f"{s['r_max']:.4f}", s["status"], f"{s['g_range']:.6f}", ", ".join(s["t_star"])]
                for m, s in ((m, r["stability"][m]["monthly"]) for m in MODELS)])
    L += table(["Mô hình", "Tháng", "n", "Vỡ nợ", "Tỷ lệ", "SE tỷ lệ", "g_t", "r_t", "LOW_N"],
               [[m, x["month"], x["n"], x["defaults"], f"{x['default_rate']:.5f}", f"{x['rate_se']:.5f}", f6(x["g"]), f"{x['r']:+.4f}",
                 "chỉ báo cáo" if x["low_n"] else ""] for m in MODELS for x in r["stability"][m]["monthly"]["months"]])
    L += ["## 4. So sánh ghép cặp", "", "Δ > 0 nghĩa là mô hình đứng trước tốt hơn.", ""]
    L += table(["Mô hình", "ROC-AUC", "ECE", "Mode R bad_rate_approved"],
               [[m, f"{r['auc'][m]:.6f}", f"{r['point'][m]['ece']:.6f}", f"{r['point'][m]['bad_rate']:.6f}"] for m in MODELS])
    for f, title in (("RANK", "RANK — ΔAUC, DeLong, δ = 0,005"), ("PROB", "PROB — ΔECE, bootstrap, δ = 0,002")):
        L += [f"### {title}", ""]
        L += table(["Cặp", "Δ", "L", "U", "Khoảng MC của L", "Khoảng MC của U", "Lớp"],
                   [[f"{m} vs {j}", f6(c["delta_hat"]), f6(c["low"]), f6(c["high"]),
                     "—" if f == "RANK" else f"[{f6(c['mc_low'][0])}; {f6(c['mc_low'][1])}]",
                     "—" if f == "RANK" else f"[{f6(c['mc_high'][0])}; {f6(c['mc_high'][1])}]", W.cell_class(c, W.DELTA[f])]
                    for (m, j), c in r["bounds"][f].items()])
    L += ["### NH-BUS — m có tệ hơn j quá δ = 0,001 không (mức α_NH)", ""]
    L += table(["m so với j", "bad_rate(m) − bad_rate(j)", "L", "Khoảng MC của L", "harm"],
               [[f"{m} vs {j}", f6(c["delta_hat"]), f6(c["low"]), f"[{f6(c['mc_low'][0])}; {f6(c['mc_low'][1])}]", W.harm_class(c, W.DELTA["BUS"])]
                for (m, j), c in r["bounds"]["BUS"].items()])
    b = r["bootstrap"]
    L += [f"Bootstrap ghép cặp phân tầng theo tháng, B = {b['B']} (dùng cuối {b['B_used']}), seed {W.SEED_MAIN}; "
          f"ô bất ổn Monte Carlo ở B: {b['unstable_at_B'] or 'không'}. USS đỉnh {r['meta']['peak_uss_gb']} GB, "
          f"thời gian {r['meta']['runtime_min']} phút.", "", "## 5. C-4 — kiểm tĩnh", ""]
    cov = r["web"]["recon_coverage"]
    L += [f"Cột tái tạo `{RECON}` (T-F4c): phủ {cov['covered']}/{cov['expected']}, thiếu {cov['missing']}, thừa {cov['extra']}, "
          f"trùng {cov['duplicates']}, NaN {cov['nan']} → {'PASS' if cov['pass'] else 'FAIL'}.", ""]
    L += table(["Mô hình", "Predictor", "Ngoài Gold đang phục vụ", "S4", "S5: số danh sách / khớp vocab V5", "UNRESOLVED", "TAX5", "Phân loại"],
               [[m, i["n_features"], ", ".join(i["not_in_served_gold"]) or "—", "đạt" if i["s4_sources_available"] else "không đạt",
                 f"{i['s5_vocab']['n_lists']} / {'bằng nhau' if i['s5_vocab']['equal'] else 'lệch: ' + ', '.join(i['s5_vocab']['differing'])}",
                 i["unresolved"], i["tax"], i["effort"]] for m, i in r["web"]["models"].items()])
    L += ["## 6. Phân tích độ nhạy", "", "### SA-1 — biên δ", ""]
    L += table(["δ", "Nhãn giữ nguyên khi δ ∈ [từ; đến)", "Giá trị đăng ký"],
               [[f, f"[{t['label_holds_from']:.6f}; {'∞' if t['label_holds_below'] is None else format(t['label_holds_below'], '.6f')})", t["nominal"]]
                for f, t in sa["SA-1"]["tipping"].items()])
    L += table(["Thay đổi", "Kết cục", "S"], [[f"δ_{x['delta']} ×{x['factor']}", verdict(x), ", ".join(x["S"])] for x in sa["SA-1"]["one_at_a_time"]]
               + [[f"RANK ×{x['rank_factor']}, PROB ×{x['prob_factor']}", verdict(x), ", ".join(x["S"])] for x in sa["SA-1"]["rank_x_prob_grid"]])
    L += ["### SA-2 — α và quy tắc đa kiểm định", ""]
    L += table(["α", "Quy tắc", "Kết cục", "S"], [[x["alpha"], x["rule"], verdict(x), ", ".join(x["S"])] for x in sa["SA-2"]["rows"]])
    L += ["### SA-3 — đại diện thay thế (chỉ báo cáo)", ""]
    L += table(["Đại diện", "Cặp", "Δ", "L", "U"], [[x["proxy"], x["pair"], f6(x["delta_hat"]), f6(x["low"]), f6(x["high"])] for x in sa["SA-3"]])
    L += ["### SA-4 — thiết kế bootstrap và seed", ""]
    L += table(["Biến thể", "B", "Ô bất ổn MC", "Kết cục", "S"],
               [[x["variant"], x["B"], len(x["mc_unstable_cells"]), verdict(x), ", ".join(x["S"])] for x in sa["SA-4"]["rows"]])
    spread = sa["SA-4"]["seed_chain_bound_spread"].values()
    L += [f"Dao động lớn nhất của cận giữa 3 chuỗi seed: L {max(x['low_range'] for x in spread):.2e}, U {max(x['high_range'] for x in spread):.2e}.", "",
          "### SA-5 — cổng STAB", ""]
    L += table(["Biến thể", "Giá trị", "Ứng viên đổi trạng thái cổng", "Kết cục"],
               [[x["variant"], ", ".join(f"{m} {v:.4f}" for m, v in x["values"].items()),
                 ", ".join(f"{m}→{x['status'][m]}" for m in x["candidates_changing_gate"]) or "không", verdict(x)] for x in sa["SA-5"]["rows"]])
    L += ["### SA-6 — lập trường DATA", ""]
    L += table(["Lập trường", "E", "Kết cục"], [[x["stance"], ", ".join(x["E"]) or "∅", verdict(x)] for x in sa["SA-6"]])
    L += ["### SA-7, SA-8", ""]
    L += table(["Thứ tự phá hòa", "Kết cục"], [[x["order"], verdict(x)] for x in sa["SA-7"]["rows"]])
    L += [f"SA-8 (hoán vị và đổi tên ứng viên): {'bất biến' if sa['SA-8']['invariant'] else 'KHÔNG bất biến'}. SA-9 không làm được (không có seed của B, B_R, C).",
          "", "## 7. Tiêu chí nghiệm thu", ""]
    L += table(["AC", "Trạng thái", "Bằng chứng"], acceptance(r))
    L += ["`UNIT_TEST`: runner không chạy pytest; kết quả nằm ở bản bàn giao. `fast_verify --scope training`: NOT_RUN (ngoại lệ P-6).", "",
          "## 8. Giới hạn", "",
          "- VALIDATION đã được xem nhiều lần; δ_PROB, δ_BUS và τ được đề xuất sau khi đã thấy số liệu. Đây là quy tắc quyết định mô tả, không phải kiểm định xác nhận.",
          "- CI giả định các hồ sơ độc lập trong tháng và không chứa phương sai huấn luyện lại hay phương sai seed.",
          "- 18 predictor UNRESOLVED (B, B_R) và 5 biến thuế TIME_EXTINCT được giữ theo D-1 = P1 (R05 §11 L-2, L-3). Không phải chứng nhận PIT-clean.",
          "- Khả thi tích hợp chỉ là kiểm tĩnh. Chưa chạy A-WEB-1..9; API hiện gán NaN im lặng cho predictor thiếu (IR-1).",
          "- Mọi giới hạn L-1..L-11 của R05 §11 vẫn áp dụng.", ""]
    return "\n".join(L)


def jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {"|".join(k) if isinstance(k, tuple) else str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.monotonic()
    r05 = (ROOT / R05).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(r05).hexdigest() != R05_SHA:
        raise Blocked("BLOCKED: R05 changed since pre-registration")
    shas = verify_inputs("before")
    levels = W.alpha_levels()
    b = 200 if args.smoke else W.bootstrap_b(Fraction(5, 100) / levels["N_H"])
    with PeakUss() as ram:
        data = load()
        stab = stability(data)
        delong, rank_parity, auc = rank_and_parity(data)
        vp = volume_parity(data)
        if not (rank_parity["ok"] and vp["ok"]):
            raise Blocked(f"BLOCKED: parity failed: rank={rank_parity}, volume={vp}")
        web = static_web(data)
        cands = candidates(data, stab, web)
        print("gates:", {m: c["gates"] for m, c in cands.items()}, flush=True)
        chains = run_chains(data, vp, b, ram, t0)
        at_b = W.make_bounds(delong, chains["main"], levels["alpha_prime"], levels["alpha_nh"])
        unstable = W.mc_unstable(at_b)
        used = merge(chains["main"], chains["double"]) if unstable else chains["main"]  # §5.3 item 7c: double once
        bounds = W.make_bounds(delong, used, levels["alpha_prime"], levels["alpha_nh"])
        selection = W.select_web(cands, bounds)
        sa = sensitivity(data, cands, bounds, delong, chains, used, selection)
        W.check_budget(time.monotonic() - t0, ram.gb)
    if not sa["SA-8"]["invariant"]:
        raise Blocked("BLOCKED: SA-8 not invariant; no label")
    verify_inputs("after")

    flags = [f"SENSITIVE_TO_{name}" for key, name in (("SA-1", "delta"), ("SA-2", "alpha"), ("SA-4", "bootstrap"), ("SA-5", "stab_gate"))
             if sa[key]["changed"]]
    flags += [f"PSI_COLUMN_SENSITIVE:{m}" for m in MODELS if stab[m]["psi"]["PSI_COLUMN_SENSITIVE"]]
    flags += [f"WARN:{m}:{g}" for m, gates in selection["warn"].items() for g in gates]
    result = {
        "label": LABEL, "authority": AUTHORITY, "promotion": "NONE", "serving_change": "NONE", "policy_change": "NONE",
        "WEB_PROTOTYPE_MODEL": selection["selected"] or selection["outcome"], "flags": flags, "levels": levels, "delta": W.DELTA,
        "selection": selection, "candidates": cands, "stability": stab, "auc": auc, "point": used["point"], "rank_parity": rank_parity,
        "volume_parity": vp, "web": web, "bounds": bounds,
        "bootstrap": {"B": b, "B_used": used["B"], "unstable_at_B": unstable, "unstable_final": W.mc_unstable(bounds), "checks": chains["checks"],
                      "seeds": {"main": W.SEED_MAIN, "double": W.SEED_DOUBLE, "sa4": list(W.SEEDS_SA4)},
                      "degenerate": {k: v["degenerate"] for k, v in chains.items() if k != "checks"}},
        "sensitivity": sa,
        "meta": {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "runtime_min": round((time.monotonic() - t0) / 60, 1),
                 "peak_uss_gb": round(ram.gb, 3), "smoke": args.smoke},
    }
    out = Path(tempfile.mkdtemp(prefix="web_selection_smoke_")) if args.smoke else ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(jsonable(result), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    (out / "report.md").write_text(report(result), encoding="utf-8", newline="\n")
    if not args.smoke:
        manifest = {
            "task": "R05 V2.1 steps 1-2, web prototype model selection", "authority": AUTHORITY, "status": "PENDING_REVIEW", "label": LABEL,
            "base_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "method_sha256": R05_SHA, "WEB_PROTOTYPE_MODEL": result["WEB_PROTOTYPE_MODEL"], "outcome": selection["outcome"], "flags": flags,
            "promotion": "NONE", "inputs": {k: {"path": INPUTS[k][0], "sha256": h, "verified": "before and after"} for k, h in shas.items()},
            "code": {p: D.sha256_stream(ROOT / p) for p in CODE_FILES}, "code_not_hashed": UNHASHED_CODE,
            "outputs": {f"{OUT}/{n}": D.sha256_stream(out / n) for n in ("results.json", "report.md")},
        }
        (ROOT / CANDIDATE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"WEB_PROTOTYPE_MODEL = {result['WEB_PROTOTYPE_MODEL']} ({selection['outcome']}); flags {flags}; outputs in {out}")


if __name__ == "__main__":
    main()
