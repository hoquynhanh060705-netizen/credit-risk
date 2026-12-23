"""TRAIN-only structural selection; no outcome or fitted preprocessing."""
from dataclasses import asdict, dataclass
import re

from credit_risk.contracts import METADATA, observed_sql, qi, schema
from credit_risk.quality.keys import check_keys
from credit_risk.quality.results import require


@dataclass(frozen=True)
class FeatureDecision:
    feature: str
    dtype: str
    observed_count: int
    distinct_count: int
    reason: str
    duplicate_of: str | None = None


@dataclass(frozen=True)
class FittedSelection:
    predictors: tuple[str, ...]
    selected: tuple[str, ...]
    decisions: tuple[FeatureDecision, ...]
    fit_rows: int

    def to_dict(self):
        return {'fit_scope': 'TRAIN_ONLY', 'target_used': False, 'imputation': False,
                'encoding': False, 'scaling': False, 'correlation_auto_drop': False,
                'duplicate_policy': 'same dtype; fingerprint screening followed by full-row equality',
                'input_predictors': list(self.predictors), 'selected_predictors': list(self.selected),
                'fit_rows': self.fit_rows, 'decisions': [asdict(d) for d in self.decisions]}


def fingerprint(con, relation, feature, dtype, key='case_id'):
    obs = observed_sql(feature, dtype)
    h = f'hash({qi(key)}, {qi(feature)}, ({obs}))'
    return con.execute(f'SELECT bit_xor({h}), SUM(CAST({h} AS HUGEINT)) FROM {qi(relation)}').fetchone()


def fit_structural_selection(con, train, predictors, *, preference=None):
    """Only this training relation is read. preference contains reviewed metadata ranks.

    Cross-dtype columns are conservatively retained: implicit floating-point coercion
    must not decide equality for large integers/decimals. No rounding or tolerance.
    """
    predictors = tuple(predictors)
    if len(predictors) != len(set(predictors)) or not predictors:
        raise ValueError('Predictors must be nonempty and unique')
    forbidden = [p for p in predictors if p in METADATA or re.search(r'(^|_)(target|label|response)(_|$)', p, re.I)]
    if forbidden:
        raise ValueError('Metadata/outcome cannot be structurally profiled: ' + str(forbidden))
    require(check_keys(con, train))
    types = dict(schema(con, train))
    if set(predictors) - set(types):
        raise ValueError('TRAIN predictor columns missing')
    ordered = sorted(predictors, key=lambda p: (preference or {}).get(p, (predictors.index(p),)))
    decisions, buckets, selected = {}, {}, set()
    rows = con.execute(f'SELECT COUNT(*) FROM {qi(train)}').fetchone()[0]
    for feature in ordered:
        dtype, q = types[feature], qi(feature)
        obs = observed_sql(feature, dtype)
        count, distinct = con.execute(f'SELECT COUNT(*) FILTER (WHERE {obs}), '
            f'COUNT(DISTINCT {q}) FILTER (WHERE {obs}) FROM {qi(train)}').fetchone()
        reason, representative = 'KEEP', None
        if not count:
            reason = 'TRAIN_ALL_MISSING'
        elif distinct <= 1:
            reason = 'TRAIN_CONSTANT'
        else:
            signature = (dtype, count, distinct, *fingerprint(con, train, feature, dtype))
            candidates = buckets.setdefault(signature, [])
            for other in candidates:
                different = con.execute(f'SELECT COUNT(*) FROM {qi(train)} WHERE '
                    f'{q} IS DISTINCT FROM {qi(other)}').fetchone()[0]
                if different == 0:
                    reason, representative = 'TRAIN_EXACT_DUPLICATE', other
                    break
            if representative is None:
                candidates.append(feature)
                selected.add(feature)
        decisions[feature] = FeatureDecision(feature, dtype, count, distinct, reason, representative)
    return FittedSelection(predictors, tuple(p for p in predictors if p in selected),
                           tuple(decisions[p] for p in predictors), rows)


def apply_selection(con, relation, output, fitted, metadata):
    columns = tuple(metadata) + fitted.selected
    if len(columns) != len(set(columns)):
        raise ValueError('Metadata overlaps predictors')
    available = dict(schema(con, relation))
    if set(columns) - set(available):
        raise ValueError('Apply input schema missing columns')
    for d in fitted.decisions:
        if d.feature in fitted.selected and available[d.feature] != d.dtype:
            raise ValueError('Predictor dtype changed: ' + d.feature)
    con.execute(f'CREATE VIEW {qi(output)} AS SELECT {", ".join(map(qi, columns))} FROM {qi(relation)}')


def compare_selection(old_predictors, fitted, old_decisions=None):
    old, new = set(old_predictors), set(fitted.selected)
    decisions = {d.feature: d for d in fitted.decisions}
    differences = []
    for feature in fitted.predictors:
        if feature in old ^ new:
            d = decisions[feature]
            prior = (old_decisions or {}).get(feature, {})
            if d.reason == 'TRAIN_CONSTANT':
                explanation = (f'TRAIN has one observed distinct value ({d.observed_count} observations); '
                    f'global audit has {prior.get("unique_non_null", "unrecorded")} distinct values. '
                    'Future splits no longer influence selection.')
            elif d.reason == 'TRAIN_ALL_MISSING':
                explanation = (f'TRAIN has no observed values; global audit observed count is '
                               f'{prior.get("non_null_count", "unrecorded")}.')
            elif d.reason == 'TRAIN_EXACT_DUPLICATE':
                explanation = f'Full TRAIN equality confirmed with {d.duplicate_of}; old representative/decision is recorded.'
            else:
                explanation = 'Retained on TRAIN; compare historical global reason and representative in old_decision.'
            differences.append({'feature': feature, 'selected_old': feature in old,
                'selected_new': feature in new, 'train_reason': d.reason,
                'train_observed_count': d.observed_count, 'train_distinct_count': d.distinct_count,
                'train_duplicate_of': d.duplicate_of, 'old_decision': prior,
                'explanation': explanation + ' A difference is not automatically a bug.'})
    return {'old_NB09_predictors': list(old_predictors), 'new_train_fitted_predictors': list(fitted.selected),
            'common': [p for p in fitted.selected if p in old],
            'removed_only_by_old': [p for p in fitted.selected if p not in old],
            'removed_only_by_new': [p for p in old_predictors if p not in new],
            'selected_count_old': len(old_predictors), 'selected_count_new': len(fitted.selected),
            'differences': differences}
