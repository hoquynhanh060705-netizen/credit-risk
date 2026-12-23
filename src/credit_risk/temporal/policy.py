from dataclasses import dataclass
from credit_risk.contracts import qi
from credit_risk.quality.keys import check_required_columns
from credit_risk.quality.results import require, result


@dataclass(frozen=True)
class TemporalEvidence:
    dataset_as_of_verified: bool = False
    dataset_contract_inherited: bool = False
    order_verified: bool = False
    anchor_verified: bool = False
    interval_verified: bool = False
    value_as_of_verified: bool = False
    production_as_of_verified: bool = False
    sources: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ('dataset_as_of_verified', 'dataset_contract_inherited', 'order_verified',
                     'anchor_verified', 'interval_verified', 'value_as_of_verified', 'production_as_of_verified'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('Evidence flags must be explicit booleans: ' + name)


def capability_matrix(evidence: TemporalEvidence):
    e = evidence
    requirements = {
        'DATASET_AS_OF_DECISION': [(e.dataset_as_of_verified, 'Independently verified dataset information set at decision')],
        'WITHIN_HISTORY_ORDERING': [(e.order_verified, 'Order-preserving transform verified')],
        'ANCHOR_RELATIVE_FILTERING': [(e.anchor_verified, 'Event representation comparable with prediction anchor')],
        'CALENDAR_RECENCY_WINDOWS': [(e.order_verified, 'Order-preserving transform verified'),
            (e.anchor_verified, 'Anchor comparability verified'), (e.interval_verified, 'Real-day interval scale verified')],
        'TEMPORAL_SNAPSHOT_VALUE_FEATURES': [(e.value_as_of_verified, 'Value-level availability/as-of at required cutoff verified')],
        'PRODUCTION_PIT': [(e.production_as_of_verified, 'Production use-case availability/as-of contract verified')],
    }
    examples = {
        'DATASET_AS_OF_DECISION': ['existing dataset-contract predictors for offline research'],
        'WITHIN_HISTORY_ORDERING': ['ordered event-only counts, concurrent-event buckets'],
        'ANCHOR_RELATIVE_FILTERING': ['verified pre-decision event eligibility'],
        'CALENDAR_RECENCY_WINDOWS': ['days_since_last', 'last_30_days', 'last_90_days'],
        'TEMPORAL_SNAPSHOT_VALUE_FEATURES': ['balance/status/DPD from value snapshots available at the scoring cutoff'],
        'PRODUCTION_PIT': ['production as-of feature retrieval with availability history'],
    }
    out = {}
    for name, requirements_for_gate in requirements.items():
        blockers = [description for verified, description in requirements_for_gate if not verified]
        status = 'BLOCKED' if blockers else 'PASS'
        if name == 'DATASET_AS_OF_DECISION' and blockers and e.dataset_contract_inherited:
            status = 'CONDITIONAL'
        out[name] = {'status': status, 'evidence': {'sources': list(e.sources),
            'verified_requirements': [d for flag, d in requirements_for_gate if flag],
            'inherited_dataset_contract': e.dataset_contract_inherited if name == 'DATASET_AS_OF_DECISION' else False},
            'blockers': blockers, 'allowed_feature_examples': examples[name] if status != 'BLOCKED' else [],
            'prohibited_feature_examples': examples[name] if status == 'BLOCKED' else []}
    out['DATASET_AS_OF_DECISION']['prohibited_feature_examples'] += [
        'infer value-level availability or production PIT from dataset contract']
    out['WITHIN_HISTORY_ORDERING']['prohibited_feature_examples'] += ['infer business chronology from num_group1 tie-breaker']
    out['TEMPORAL_SNAPSHOT_VALUE_FEATURES']['prohibited_feature_examples'] += ['backdate current balance/status/DPD to creation date']
    return out


def evidence_from_nb12(policy, *, inherited_dataset_contract=False, sources=()):
    """Preserve NB12 flags; never infer availability from its generic allowance."""
    return TemporalEvidence(dataset_contract_inherited=inherited_dataset_contract,
        order_verified=policy.get('order_transform_verified', False),
        anchor_verified=policy.get('anchor_comparability_verified', False),
        interval_verified=policy.get('interval_scale_verified', False),
        value_as_of_verified=policy.get('availability_time_verified', False),
        sources=tuple(sources))


def check_event_boundary(con, relation, event_column, anchor_column='date_decision', *,
                         evidence=TemporalEvidence(), strict=True):
    """Validate an explicit boundary only with verified ordering/anchor evidence.

    Does not filter records or infer value/production availability from event dates.
    """
    require(check_required_columns(con, relation, [event_column, anchor_column]))
    if not (evidence.order_verified and evidence.anchor_verified):
        return result('event_boundary', relation, 'UNVERIFIED',
                      'verified order and anchor comparability', 1,
                      'Temporal boundary cannot be certified; records remain unchanged', warning=True)
    event, anchor = (f'TRY_CAST({qi(c)} AS DATE)' for c in (event_column, anchor_column))
    bad = con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE '
                      f'{event} IS NULL OR {anchor} IS NULL OR '
                      f'{event} {">=" if strict else ">"} {anchor}').fetchone()[0]
    return result('event_boundary', relation, bad, 0, bad,
                  'Event must precede anchor' if strict else 'Event must not follow anchor')
