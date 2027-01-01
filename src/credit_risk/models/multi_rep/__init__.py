"""DEC-EXP-028 Multi-Representation Modeling Package (Tabular LR/TabM, Dual-GRU, DeepSets, 2-Hop HeteroGNN)."""

from credit_risk.models.multi_rep.graph_hetero_2hop import (
    Hetero2HopGraphStore,
    HeteroEgoGNN2Hop,
    PaymentMonthPreprocessor,
    build_hetero_2hop_graph_store,
    hetero_2hop_loss,
    make_hetero_2hop_batch,
    predict_hetero_2hop,
)
from credit_risk.models.multi_rep.linear_lr import LinearCreditModel, LinearTabularPreprocessor
from credit_risk.models.multi_rep.sequence_gru import (
    DualSequenceStore,
    DualStreamGRUModel,
    SequenceStreamPreprocessor,
    build_dual_sequence_store,
    dual_gru_loss,
    finite_masked_softmax,
    make_dual_seq_batch,
    predict_dual_gru,
)
from credit_risk.models.multi_rep.set_deepsets import (
    AttentionDeepSetsModel,
    ContractSetPreprocessor,
    ContractSetStore,
    build_contract_set_store,
    make_set_batch,
    predict_deepsets,
)
from credit_risk.models.multi_rep.temporal_oof import (
    DEFAULT_EMBARGO_DAYS,
    LABEL_LAG_DISCLOSURE,
    CaseAnchorPreprocessor,
    TemporalOOFFold,
    build_expanding_temporal_oof_folds,
    fit_fold_vocabulary,
    load_state_dict_npz,
    save_state_dict_npz,
)

__all__ = [
    "AttentionDeepSetsModel",
    "CaseAnchorPreprocessor",
    "ContractSetPreprocessor",
    "ContractSetStore",
    "DEFAULT_EMBARGO_DAYS",
    "DualSequenceStore",
    "DualStreamGRUModel",
    "Hetero2HopGraphStore",
    "HeteroEgoGNN2Hop",
    "LABEL_LAG_DISCLOSURE",
    "LinearCreditModel",
    "LinearTabularPreprocessor",
    "PaymentMonthPreprocessor",
    "SequenceStreamPreprocessor",
    "TemporalOOFFold",
    "build_contract_set_store",
    "build_dual_sequence_store",
    "build_expanding_temporal_oof_folds",
    "build_hetero_2hop_graph_store",
    "dual_gru_loss",
    "finite_masked_softmax",
    "fit_fold_vocabulary",
    "hetero_2hop_loss",
    "load_state_dict_npz",
    "make_dual_seq_batch",
    "make_hetero_2hop_batch",
    "make_set_batch",
    "predict_deepsets",
    "predict_dual_gru",
    "predict_hetero_2hop",
    "save_state_dict_npz",
]
