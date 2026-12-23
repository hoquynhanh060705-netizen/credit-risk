"""TASK 05 (SPEC-TASK05-MODEL-SELECTION-V3): gates, Pareto, MCDA and the evidence-gap test on STORED evidence.

Pure functions. Nothing here fits, scores or reads a model or a dataset. POST-LOCKBOX EXPLORATORY, authority DEC-EXP-016;
no label computed here is a deployment decision. Section numbers refer to docs/plans/plan_task05_model_selection.md.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from credit_risk.evaluation import decision_analysis as DA
from credit_risk.evaluation import multimodel_diagnostics as D

LABEL = D.LABEL
TIE = 1e-12
HALF = Fraction(1, 2)
CORNER_BUDGET = 4096        # §6.5 step A
GATE_PROOF_BUDGET = 10      # §6.5 step B: at most 2**10 gate combinations
FAMILIES = ("RANK", "PROB", "STAB", "BUS")
STRUCTURES = ("SEPARATE", "MERGED_RANK_BUS")
GATES = ("SP-1", "SP-2", "SP-3", "SP-4")
NONE_ROBUST = ("NONE", "NONE_ROBUST")
BANNED_REPRESENTATIVES = frozenset({"gini", "ks", "log_loss", "brier"})


@dataclass(frozen=True)
class Rep:
    metric: str
    direction: int  # +1: higher is better; -1: lower is better


# §4: first representative of each family is the primary one.
DEFAULT_CONFIG: dict[str, tuple[Rep, ...]] = {
    "RANK": (Rep("roc_auc", 1), Rep("ap", 1), Rep("mode_r_bad_rate_approved", -1), Rep("mode_r_capture_decline_review", 1)),
    "PROB": (Rep("ece", -1), Rep("abs_mean_pd_minus_rate", -1)),
    "STAB": (Rep("psi", -1), Rep("max_abs_gap_month", -1)),
    "BUS": (Rep("mode_p_utility", 1), Rep("mode_r_utility_base", 1), Rep("mode_r_utility_lgd0.30_m0.02", 1),
            Rep("mode_r_utility_lgd0.30_m0.10", 1), Rep("mode_r_utility_lgd0.60_m0.02", 1), Rep("mode_r_utility_lgd0.60_m0.10", 1)),
}

Label = tuple[str, str]


# ================================================================ documents (§5.2, §5.5, §5.7)
def parse_md_table(text: str, heading: str) -> list[dict[str, str]]:
    """First markdown table after the line that starts with `heading`; cells verbatim."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise ValueError(f"heading not found: {heading}")
    i = start + 1
    while i < len(lines) and not lines[i].startswith("|"):
        if lines[i].startswith("#"):
            raise ValueError(f"no table under heading: {heading}")
        i += 1
    block = []
    while i < len(lines) and lines[i].startswith("|"):
        block.append([c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]])
        i += 1
    if len(block) < 3:
        raise ValueError(f"no table under heading: {heading}")
    return [dict(zip(block[0], row)) for row in block[2:]]


def find_anchored(text: str, heading: str, prefix: str | None, substring: str | None, heading_is_prefix: bool = False) -> dict[str, Any]:
    """Anchored token: exactly one heading; inside its section exactly one line with `prefix`, and that line holds `substring`."""
    missing = {"status": "NOT_FOUND", "line": None, "line_sha256": None}
    lines = text.splitlines()
    heads = [i for i, line in enumerate(lines) if (line.startswith(heading) if heading_is_prefix else line == heading)]
    if len(heads) != 1:
        return missing
    start = heads[0]
    hit = start
    if prefix is not None:
        level = len(lines[start]) - len(lines[start].lstrip("#"))
        end = next((j for j in range(start + 1, len(lines)) if re.match(rf"#{{1,{level}}} ", lines[j])), len(lines))
        matches = [j for j in range(start + 1, end) if lines[j].startswith(prefix)]
        if len(matches) != 1 or substring not in lines[matches[0]]:
            return missing
        hit = matches[0]
    return {"status": "FOUND", "line": hit + 1, "line_sha256": hashlib.sha256(lines[hit].encode("utf-8")).hexdigest()}


E03_PLAN_PATH = "docs/plans/plan_e03_grand_ensemble.md"
E03_SPEC_ID = "SPEC-E03-GRAND-ENSEMBLE-V1"
# §5.7: ("fields", input id, JSON paths) or ("e03", input id, ensemble key); None = no source.
FIT_SPLIT_SPECS: dict[str, tuple | None] = {
    "v5_platt": ("fields", "I23", ("fit_dataset",)),
    "sr11_7_platt": ("fields", "I24", ("fit_dataset",)),
    "B": ("fields", "I25", ("fit_dataset",)),
    "B_R": ("fields", "I26", ("fit_dataset",)),
    "C": ("fields", "I27", ("fit_dataset",)),
    "tabm_avg3": ("fields", "I33", ("data.preprocessor_fit_split", "data.early_stopping_split")),
    "e05_logit_stack_t1": ("fields", "I28", ("fit_split",)),
    "lgbm_p2_seq": None,
    "ens_p2_tabm": ("e03", "I29", "ens_p2_tabm"),
    "lgbm_p2_e08_full": None,
    "e08_ens_p2_gnn_tabm": ("e03", "I30", "ens_p2_gnn_tabm"),
    "ens_e10_static": ("e03", "I31", "ens_e10_static"),
    "ens_e10_gated_lr": ("fields", "I32", ("fitted_on",)),
}


def _dig(doc: Any, path: str) -> Any:
    for key in path.split("."):
        doc = doc.get(key) if isinstance(doc, dict) else None
    return doc


def read_fit_split(model_id: str, sources: Mapping[str, Any], specs: Mapping[str, tuple | None] = FIT_SPLIT_SPECS) -> dict[str, Any]:
    """Split on which the final probability map was fitted, only from the pinned fields or chains of §5.7."""
    missing = {"value": None, "source": "NONE", "reason_code": "FIT_SPLIT_SOURCE_MISSING"}
    spec = specs.get(model_id)
    if spec is None:
        return missing
    kind, source_id, what = spec
    doc = sources.get(source_id)
    if kind == "fields":
        raw = [_dig(doc, path) for path in what]
        if not all(isinstance(v, str) and v.strip() for v in raw):
            return missing
        return {"value": [v.split()[0].lower() for v in raw], "source": f"{source_id}:{'|'.join(what)}", "reason_code": None}
    chain_ok = (_dig(doc, f"{what}.spec_id") == E03_SPEC_ID and sources.get("T-E03") is True and sources.get("I34_sha256") is not None
                and isinstance(doc, dict) and doc.get("inputs", {}).get(E03_PLAN_PATH) == sources.get("I34_sha256"))
    if not chain_ok:
        return missing
    return {"value": ["train_stop"], "source": f"{source_id}:{what}.spec_id+inputs[I34]+T-E03", "reason_code": None}


# ================================================================ gates (§5.5)
_VALIDITY_KEYS = ("log_loss", "brier", "ece", "mean_pd_minus_rate", "n_clipped_low", "n_clipped_high")


def _clean_fit_split(fit_split: Any) -> list[str] | None:
    """Fail closed: only a non-empty list or tuple of non-blank strings names a fit split."""
    if not isinstance(fit_split, (list, tuple)) or not fit_split or not all(isinstance(s, str) and s.strip() for s in fit_split):
        return None
    return [s.strip().lower() for s in fit_split]


def probability_validity(row: Mapping[str, Any], naive_row: Mapping[str, Any], fit_split: Sequence[str] | None) -> dict[str, Any]:
    """SP-3 (a)-(e). Reads numbers only, never the pipeline name or probability type."""
    values = [r.get(k) for r in (row, naive_row) for k in _VALIDITY_KEYS]
    splits = _clean_fit_split(fit_split)
    if splits is None or any(v is None or not math.isfinite(v) for v in values):
        return {"status": "MISSING", "checks": {}}
    checks = {
        "no_clipping": row["n_clipped_low"] + row["n_clipped_high"] == 0,
        "not_fit_on_validation": not any("validation" in s for s in splits),
        "calibration_beats_constant": row["ece"] < naive_row["ece"] and abs(row["mean_pd_minus_rate"]) < abs(naive_row["mean_pd_minus_rate"]),
        "scores_beat_constant": row["log_loss"] < naive_row["log_loss"] and row["brier"] < naive_row["brier"],
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def evaluate_gates(facts: Mapping[str, Any], retrospective: bool = False) -> dict[str, str]:
    """facts: v, p, note (R03 §D.1) and validity (SP-3 status). Compatibility and integration effort are not inputs."""
    return {
        "SP-1": "PASS" if facts["v"] == "VERIFIED" else "FAIL",
        "SP-2": "PASS" if retrospective or facts["p"] != "CONFIRMED" else "FAIL",
        "SP-3": facts["validity"],
        "SP-4": "FAIL" if "POST-PROBE" in facts["note"] else "PASS",
    }


def eligible(gates: Mapping[str, Mapping[str, str]]) -> list[str]:
    return [m for m, g in gates.items() if all(s == "PASS" for s in g.values())]


def pe_global(token_found: Mapping[str, bool]) -> dict[str, str]:
    """Global production gates cannot PASS in TASK 05: a found limitation is FAIL, an absent token is MISSING."""
    return {f"PE-G{i}": "FAIL" if token_found.get(f"T-G{i}") else "MISSING" for i in range(1, 7)}


def production_eligible(global_gates: Mapping[str, str], model_gates: Mapping[str, Mapping[str, str]]) -> list[str]:
    if not all(s == "PASS" for s in global_gates.values()):
        return []
    return eligible(model_gates)


# ================================================================ Pareto and uncertainty (§6.3)
def pareto_front(values: Mapping[str, Sequence[float]], directions: Sequence[int]) -> set[str]:
    """Standard dominance. Missing or non-finite values are an error: the caller picks complete dimensions."""
    oriented = {}
    for name, vec in values.items():
        if any(v is None or not math.isfinite(v) for v in vec):
            raise ValueError(f"missing or non-finite value for {name}")
        oriented[name] = [d * v for d, v in zip(directions, vec)]
    return {a for a, va in oriented.items()
            if not any(all(x >= y for x, y in zip(vb, va)) and any(x > y for x, y in zip(vb, va)) for vb in oriented.values())}


def uncertainty_annotation(delta: float, ci: tuple[float, float] | None, eps: float | None) -> str:
    if ci is not None:
        return "BEYOND_UNCERTAINTY" if ci[0] > 0 or ci[1] < 0 else "WITHIN_UNCERTAINTY"
    if eps is not None:
        return "BEYOND_EPS_APPROX" if abs(delta) > eps else "WITHIN_EPS_APPROX"
    return "UNCERTAINTY_MISSING"


PAIR_METRIC = {"roc_auc": "delta_auc", "ap": "delta_ap", "ece": "delta_ece"}
MODE_R_METRIC = {"mode_r_bad_rate_approved": "bad_rate_approved", "mode_r_capture_decline_review": "capture_decline_review",
                 "mode_r_utility_base": "utility_base_per_case"}


def match_pair_ci(a: str, b: str, metric: str, tables: Mapping[str, Any]) -> dict[str, Any] | None:
    """Stored paired CI for exactly this pair and metric, oriented as a minus b. None when no such CI exists."""
    if metric in PAIR_METRIC:
        for row in tables["pairs"]:
            if row["metric"] != PAIR_METRIC[metric] or {row["a"], row["b"]} != {a, b} or row.get("status") != "EVALUATED":
                continue
            if str(row.get("ci_valid")) == "False" or not row.get("ci_low") or not row.get("ci_high"):
                continue
            delta, low, high = float(row["delta"]), float(row["ci_low"]), float(row["ci_high"])
            if row["a"] != a:
                delta, low, high = -delta, -high, -low
            return {"delta": delta, "ci_low": low, "ci_high": high, "source": f"pairs:{row.get('pair', '')}"}
    elif metric in MODE_R_METRIC and tables["mode_r_reference"] in (a, b):
        reference = tables["mode_r_reference"]
        other = b if a == reference else a
        for row in tables["mode_r"]:
            if row["model_id"] == other and row["metric"] == MODE_R_METRIC[metric]:
                delta, low, high = float(row["delta_vs_v5_platt"]), float(row["ci_low"]), float(row["ci_high"])
                if a == reference:
                    delta, low, high = -delta, -high, -low
                return {"delta": delta, "ci_low": low, "ci_high": high, "source": "mode_r_vs_reference"}
    return None


# ================================================================ MCDA (§6.4)
def minmax_normalize(values: Mapping[str, float], direction: int) -> tuple[dict[str, float], bool]:
    """Oriented min-max within the compared set; (z, no_spread)."""
    low, high = min(values.values()), max(values.values())
    if high == low:
        return {m: 0.0 for m in values}, True
    return {m: (v - low if direction > 0 else high - v) / (high - low) for m, v in values.items()}, False


def simplex_grid(k: int, step: Fraction = Fraction(1, 20)) -> list[tuple[Fraction, ...]]:
    n = int(1 / step)

    def compose(slots: int, total: int):
        if slots == 1:
            yield (total,)
            return
        for i in range(total + 1):
            for rest in compose(slots - 1, total - i):
                yield (i, *rest)

    return [tuple(Fraction(i, n) for i in parts) for parts in compose(k, n)]


@lru_cache(maxsize=None)
def _weights(k: int) -> np.ndarray:
    return np.array([[float(w) for w in row] for row in simplex_grid(k)])


def competition_ranks(scores: Mapping[str, float], tol: float = TIE) -> dict[str, int]:
    return {m: 1 + sum(other - s > tol for other in scores.values()) for m, s in scores.items()}


def structure_frequency(counts_by_combo: Sequence[Mapping[str, int]], n_weights: int) -> dict[str, dict[str, Fraction]]:
    """Share of rank-1-alone, every representative combination carrying the same mass."""
    return {m: {"freq": Fraction(sum(c[m] for c in counts_by_combo), n_weights * len(counts_by_combo)),
                "min_r": Fraction(min(c[m] for c in counts_by_combo), n_weights)} for m in counts_by_combo[0]}


def check_family_config(selection: Sequence[tuple[str, str]]) -> None:
    """One MCDA configuration: at most one representative per family, none of the banned (double-counting) metrics."""
    families = [f for f, _ in selection]
    if len(families) != len(set(families)):
        raise ValueError(f"more than one representative per family: {selection}")
    banned = [m for _, m in selection if m in BANNED_REPRESENTATIVES]
    if banned:
        raise ValueError(f"banned representative: {banned}")


def decide(front: set[str], reference_winner: str | None, freqs: Mapping[str, Mapping[str, Fraction]]) -> Label:
    c = reference_winner
    if c is not None and c in front and freqs and all(f[c] > HALF for f in freqs.values()):
        return (c, "SELECTED_ROBUST")
    return NONE_ROBUST


def _slots(families: Sequence[str]) -> dict[str, list[tuple[str, ...]]]:
    out = {"SEPARATE": [(f,) for f in families]}
    if "RANK" in families and "BUS" in families:
        out["MERGED_RANK_BUS"] = [("RANK", "BUS")] + [(f,) for f in families if f not in ("RANK", "BUS")]
    return out


def evaluate_mcda(E: Sequence[str], cells: Mapping[str, Mapping[str, Any]], config: Mapping[str, Sequence[Rep]]) -> dict[str, Any]:
    """Families are scored only when their primary representative is complete in E; nothing is imputed."""
    families = [f for f in FAMILIES if f in config]
    absent = lambda rep: sorted(m for m in E if cells[m].get(rep.metric) is None)
    scored = [f for f in families if not absent(config[f][0])]
    out: dict[str, Any] = {"scored": scored, "not_scored": {f: absent(config[f][0]) for f in families if f not in scored},
                           "front": set(E), "reference": {"z": {}, "scores": {}, "ranks": {}, "winner": None}, "structures": {},
                           "representative_combos": [], "n_combos_dropped": 0, "no_spread": []}
    if not scored:
        return out
    reps = {f: [r for r in config[f] if not absent(r)] for f in scored}
    combos = list(product(*(reps[f] for f in scored)))
    out["n_combos_dropped"] = math.prod(len(config[f]) for f in scored) - len(combos)
    out["representative_combos"] = [[(f, r.metric) for f, r in zip(scored, combo)] for combo in combos]
    z: dict[Rep, np.ndarray] = {}
    for f in scored:
        for rep in reps[f]:
            norm, flat = minmax_normalize({m: cells[m][rep.metric] for m in E}, rep.direction)
            z[rep] = np.array([norm[m] for m in E])
            if flat:
                out["no_spread"].append(rep.metric)
    out["front"] = pareto_front({m: [cells[m][config[f][0].metric] for f in scored] for m in E}, [config[f][0].direction for f in scored])
    primary_z = {f: z[config[f][0]] for f in scored}
    ref_vec = np.mean([primary_z[f] for f in scored], axis=0)
    scores = {m: float(ref_vec[i]) for i, m in enumerate(E)}
    ranks = competition_ranks(scores)
    top = [m for m in E if ranks[m] == 1]
    out["reference"] = {"z": {f: {m: float(primary_z[f][i]) for i, m in enumerate(E)} for f in scored}, "scores": scores, "ranks": ranks,
                        "winner": top[0] if len(top) == 1 else None}
    for name, slots in _slots(scored).items():
        weights = _weights(len(slots))
        alone, tied = [], []
        for combo in combos:
            rep_of = dict(zip(scored, combo))
            matrix = np.column_stack([np.mean([z[rep_of[f]] for f in slot], axis=0) for slot in slots])  # models x slots
            s = weights @ matrix.T
            is_top = s.max(axis=1, keepdims=True) - s <= TIE
            n_top = is_top.sum(axis=1, keepdims=True)
            alone.append({m: int((is_top & (n_top == 1))[:, i].sum()) for i, m in enumerate(E)})
            tied.append({m: int((is_top & (n_top > 1))[:, i].sum()) for i, m in enumerate(E)})
        freq = structure_frequency(alone, len(weights))
        out["structures"][name] = {"slots": slots, "n_weights": len(weights), "alone": alone, "tied": tied,
                                   "freq": {m: freq[m]["freq"] for m in E}, "min_r": {m: freq[m]["min_r"] for m in E}}
    return out


def select_core(E: Sequence[str], cells: Mapping[str, Mapping[str, Any]], config: Mapping[str, Sequence[Rep]]) -> Label:
    """§6.4. Pure: it never calls the gap test."""
    if len(E) == 0:
        return ("NONE", "NO_ELIGIBLE_CANDIDATE")
    if len(E) == 1:
        return ("NONE", "SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION")
    info = evaluate_mcda(E, cells, config)
    return decide(info["front"], info["reference"]["winner"], {k: v["freq"] for k, v in info["structures"].items()})


def final_prototype_label(L0: Label, s5_class: str) -> Label:
    if s5_class in ("NO_GAP", "NOT_DECISION_CRITICAL"):
        return L0
    if s5_class == "DECISION_CRITICAL":
        return ("NONE", "PENDING_DECISION_CRITICAL_EVIDENCE")
    return ("NONE", "UNDETERMINED_EVIDENCE_GAP")


# ================================================================ evidence-gap test (§6.5)
def pair_bounds(cells: Mapping[str, Mapping[str, Any]], E: Sequence[str], rep: Rep) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of z_c - z_r (min-max within E) over every real value of the missing cells of this metric."""
    values = [cells[m].get(rep.metric) for m in E]
    n = len(E)
    if all(v is not None for v in values):
        norm, _ = minmax_normalize(dict(zip(E, values)), rep.direction)
        z = np.array([norm[m] for m in E])
        diff = z[:, None] - z[None, :]
        return diff, diff.copy()
    observed = [v for v in values if v is not None]
    spread = max(observed) - min(observed) if observed else 0
    lb, ub = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if values[i] is None or values[j] is None:
                lb[i, j], ub[i, j] = -1.0, 1.0
            else:
                # the true spread can only be wider, so the difference shrinks towards 0 and keeps its sign
                d = rep.direction * (values[i] - values[j]) / spread if spread > 0 else 0.0
                lb[i, j], ub[i, j] = min(d, 0.0), max(d, 0.0)
    return lb, ub


def bound_check(E_by_gate_combo: Sequence[Sequence[str]], cells: Mapping[str, Mapping[str, Any]],
                config: Mapping[str, Sequence[Rep]]) -> dict[str, Any]:
    """Step B: a sufficient proof that the full-evidence label is the same for every completion. Failure proves nothing."""
    families = [f for f in FAMILIES if f in config]
    rep_combos = list(product(*(config[f] for f in families)))
    combos = []
    for E in E_by_gate_combo:
        E = list(E)
        if len(E) <= 1:
            label = ("NONE", "NO_ELIGIBLE_CANDIDATE" if not E else "SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION")
            combos.append({"E": E, "label": label, "freq_lb": {}, "freq_ub": {}})
            continue
        n = len(E)
        diag = np.eye(n, dtype=bool)
        bounds = {rep: pair_bounds(cells, E, rep) for f in families for rep in config[f]}
        ref_lb = np.mean([bounds[config[f][0]][0] for f in families], axis=0)
        ref_ub = np.mean([bounds[config[f][0]][1] for f in families], axis=0)
        freq = {"lb": {}, "ub": {}}
        for name, slots in _slots(families).items():
            weights = _weights(len(slots))
            counts = {"lb": np.zeros(n, dtype=np.int64), "ub": np.zeros(n, dtype=np.int64)}
            for combo in rep_combos:
                rep_of = dict(zip(families, combo))
                for side, idx in (("lb", 0), ("ub", 1)):
                    stacked = np.stack([np.mean([bounds[rep_of[f]][idx] for f in slot], axis=0) for slot in slots])  # slots x c x r
                    wins = ((np.tensordot(weights, stacked, axes=1) > TIE) | diag).all(axis=2)  # weights x c
                    counts[side] += wins.sum(axis=0)
            for side in counts:
                freq[side][name] = {m: Fraction(int(counts[side][i]), len(weights) * len(rep_combos)) for i, m in enumerate(E)}

        def better_somewhere(c: str, r: str) -> bool:
            for f in families:
                rep = config[f][0]
                a, b = cells[c].get(rep.metric), cells[r].get(rep.metric)
                if a is not None and b is not None and rep.direction * (a - b) > 0:
                    return True
            return False

        label = None
        for i, c in enumerate(E):
            rivals = [j for j in range(n) if j != i]
            if (all(better_somewhere(c, E[j]) for j in rivals) and all(ref_lb[i, j] > TIE for j in rivals)
                    and all(freq["lb"][s][c] > HALF for s in freq["lb"])):
                label = (c, "SELECTED_ROBUST")
                break
        if label is None and all(
                any(ref_ub[i, j] <= TIE for j in range(n) if j != i) or any(freq["ub"][s][c] <= HALF for s in freq["ub"])
                for i, c in enumerate(E)):
            label = NONE_ROBUST
        combos.append({"E": E, "label": label, "freq_lb": freq["lb"], "freq_ub": freq["ub"]})
    labels = {c["label"] for c in combos}
    proved = len(labels) == 1 and None not in labels
    return {"status": "PROVED" if proved else "NOT_PROVED", "label": next(iter(labels)) if proved else None, "combos": combos}


def search_counterexample(L0: Label, unknowns: Sequence[tuple[str, str]], options: Mapping[tuple[str, str], Sequence[Any] | None],
                          evaluate: Callable[[dict], Label], budget: int = CORNER_BUDGET) -> dict[str, Any]:
    """Step A: joint corner enumeration over all unknown cells. It can only find counterexamples, never prove invariance."""
    out: dict[str, Any] = {"status": "SEARCHED", "n_total": 2 ** len(unknowns), "n_evaluated": 0, "counterexamples": []}
    if any(options[u] is None for u in unknowns):
        return {**out, "status": "NO_CORNER"}
    if out["n_total"] > budget:
        return {**out, "status": "SEARCH_SKIPPED_BUDGET"}
    for values in product(*(options[u] for u in unknowns)):
        assignment = dict(zip(unknowns, values))
        label = evaluate(assignment)
        out["n_evaluated"] += 1
        if label != L0:
            out["counterexamples"].append({"assignment": assignment, "label": label})
    return out


def classify_gap(L0: Label, gates: Mapping[str, Mapping[str, str]], cells: Mapping[str, Mapping[str, Any]],
                 config: Mapping[str, Sequence[Rep]], select_fn: Callable | None = None, bound_fn: Callable | None = None) -> dict[str, Any]:
    """§6.5. `gates` lists every candidate; unknowns are the missing gate and value cells of candidates that could enter E."""
    select_fn = select_fn or select_core
    bound_fn = bound_fn or bound_check
    metrics = [r.metric for f in config for r in config[f]]
    can_enter = [m for m in gates if "FAIL" not in gates[m].values()]
    gate_unknowns = [(m, g) for m in can_enter for g, s in gates[m].items() if s == "MISSING"]
    value_unknowns = [(m, k) for m in can_enter for k in metrics if cells[m].get(k) is None]
    unknowns = gate_unknowns + value_unknowns
    if not unknowns:
        return {"s5_class": "NO_GAP", "unknowns": [], "followup_cells": [],
                "search": {"status": "NOT_NEEDED", "n_total": 0, "n_evaluated": 0, "counterexamples": []},
                "proof": {"status": "NOT_NEEDED", "label": None, "combos": []}}

    def gates_with(assignment: Mapping) -> dict:
        return {m: {g: assignment.get((m, g), s) for g, s in gates[m].items()} for m in gates}

    def evaluate(assignment: dict) -> Label:
        filled = {m: dict(cells[m]) for m in gates}
        for (m, key), v in assignment.items():
            if key not in gates[m]:
                filled[m][key] = v
        return select_fn(eligible(gates_with(assignment)), filled, config)

    options: dict[tuple[str, str], Sequence[Any] | None] = {u: ("PASS", "FAIL") for u in gate_unknowns}
    for m, key in value_unknowns:
        observed = {cells[c][key] for c in gates if cells[c].get(key) is not None}
        options[(m, key)] = (min(observed), max(observed)) if len(observed) >= 2 else None
    search = search_counterexample(L0, unknowns, options, evaluate)
    if len(gate_unknowns) > GATE_PROOF_BUDGET:
        proof = {"status": "PROOF_SKIPPED_BUDGET", "label": None, "combos": []}
    else:
        E_by_combo = [eligible(gates_with(dict(zip(gate_unknowns, values))))
                      for values in product(("PASS", "FAIL"), repeat=len(gate_unknowns))]
        proof = bound_fn(E_by_combo, cells, config)
    proved = proof["label"] if proof["status"] == "PROVED" else None
    if proved == L0 and search["counterexamples"]:
        raise RuntimeError("gap test is inconsistent: invariance proved and a counterexample found")
    if search["counterexamples"] or (proved is not None and proved != L0):
        s5_class = "DECISION_CRITICAL"
    elif proved == L0:
        s5_class = "NOT_DECISION_CRITICAL"
    else:
        s5_class = "UNDETERMINED"
    return {"s5_class": s5_class, "unknowns": unknowns, "followup_cells": unknowns if s5_class == "DECISION_CRITICAL" else [],
            "search": search, "proof": proof}


# ================================================================ provenance, invariance, report guard
_LEVELS = {"V": ["VERIFIED", "REPORTED", "HYPOTHESIS"], "L": ["L1", "L2", "L3", "L4", "L5"],
           "P": ["NOT_DETECTED", "UNTESTED", "SUSPECTED", "CONFIRMED"]}


def min_level(levels: Sequence[str], axis: str) -> str:
    """Derived values take the weakest V, the weakest L and the highest-risk P of their inputs."""
    order = _LEVELS[axis]
    known = [x for x in levels if x in order]
    return max(known, key=order.index) if known else "—"


_ALIAS = re.compile(r"(?<![A-Za-z0-9_])m\d\d(?![A-Za-z0-9_.])")


def _canonical(obj: Any, inverse: Mapping[str, str]) -> Any:
    """Undo aliases and make every collection order-free."""
    if isinstance(obj, Mapping):
        return {_canonical(k, inverse): _canonical(v, inverse) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        items = [_canonical(v, inverse) for v in obj]
        if all(isinstance(v, str) for v in items):
            return sorted(items)
        if all(isinstance(v, dict) for v in items):
            return sorted(items, key=lambda row: repr(sorted((k, round(v, 9) if isinstance(v, float) else v) for k, v in row.items())))
        return items
    if isinstance(obj, str):
        text = _ALIAS.sub(lambda match: inverse.get(match.group(0), match.group(0)), obj)
        return "|".join(sorted(text.split("|"))) if "|" in text else text
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _differences(a: Any, b: Any, path: str) -> list[str]:
    if isinstance(a, float) or isinstance(b, float):
        same = isinstance(a, (int, float)) and isinstance(b, (int, float)) and (abs(a - b) <= TIE or (math.isnan(a) and math.isnan(b)))
        return [] if same else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys differ {sorted(map(str, set(a) ^ set(b)))[:4]}"]
        return [d for k in a for d in _differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def check_invariance(run_fn: Callable[[list[str], dict[str, str]], dict[str, Any]], candidates: Sequence[str], seed: int) -> dict[str, Any]:
    """§7.1: baseline vs permuted vs permuted-and-aliased, all on the same loaded inputs. run_fn returns {labels, tables}."""
    rng = np.random.default_rng(seed)
    n = len(candidates)
    permuted = [candidates[i] for i in rng.permutation(n)]
    alias_order = rng.permutation(n)
    alias = {c: f"m{alias_order[i] + 1:02d}" for i, c in enumerate(candidates)}
    baseline = run_fn(list(candidates), {})
    reference = _canonical({"labels": baseline["labels"], "tables": baseline["tables"]}, {})
    rows, mismatches = [], []
    for variant, order, amap in (("V1_PERMUTED", permuted, {}), ("V2_PERMUTED_ALIASED", permuted[::-1], alias)):
        out = run_fn(list(order), dict(amap))
        got = _canonical({"labels": out["labels"], "tables": out["tables"]}, {v: k for k, v in amap.items()})
        parts = [("labels", reference["labels"], got["labels"])]
        parts += [(name, reference["tables"][name], got["tables"].get(name, [])) for name in reference["tables"]]
        for name, a, b in parts:
            diff = _differences(a, b, name)
            rows.append({"variant": variant, "table": name, "n_rows": len(a), "n_mismatch": len(diff), "pass": not diff})
            mismatches += [f"{variant} {d}" for d in diff[:3]]
    return {"pass": all(r["pass"] for r in rows), "baseline": baseline, "variants": rows, "mismatches": mismatches}


def guard_input(rel: str) -> str:
    """Set R is never opened, and only text evidence is an input (no parquet, no code)."""
    DA.guard_path(rel)
    if not rel.lower().endswith((".csv", ".json", ".md")):
        raise PermissionError(f"input type not allowed: {rel}")
    return rel


EXTRA_FORBIDDEN_T05 = ("production-ready", "sẵn sàng production", "sẵn sàng triển khai", "triển khai production", "chứng nhận pit",
                       "đã sạch pit", "mô hình phục vụ mới", "đã chứng minh không đổi")


def check_report_t05(text: str, limits_text: str) -> dict[str, Any]:
    """§9.3: the TASK 04 report guard plus the TASK 05 phrases, outside the verbatim limitations block."""
    base = DA.check_report(text, limits_text)
    body = text.replace(f"{DA.LIMITS_BEGIN}\n{limits_text}\n{DA.LIMITS_END}", " ")
    low = re.sub(r"`[^`]*`", " ", body).lower()
    violations = base["violations"] + [p for p in EXTRA_FORBIDDEN_T05 if p in low]
    return {"pass": bool(base["limits_block_ok"] and not violations), "limits_block_ok": base["limits_block_ok"], "violations": violations}
