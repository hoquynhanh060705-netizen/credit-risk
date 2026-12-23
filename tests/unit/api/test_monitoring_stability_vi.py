"""Wave 3 Slice 3C: Vietnamese names on the CSI table; the TRAIN_FIT -> VALIDATION guard and the artifact stay untouched."""

from __future__ import annotations

import hashlib
import json

import pytest

from credit_risk.api.config import APIConfig
from credit_risk.api.repository import SourceUnavailableError
from credit_risk.api.service import DOMAIN_LABEL_VI, FEATURE_METADATA_W4, DecisionSupportService


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    svc = DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("w3c") / "audit.db"))
    if not svc.config.stability_report_path.exists():
        pytest.skip("stability report artifact not available")
    return svc


def test_every_drifting_feature_has_a_vietnamese_name_and_domain(service) -> None:
    before = hashlib.sha256(service.config.stability_report_path.read_bytes()).hexdigest()
    out = service.get_monitoring_stability()
    assert out.top_drifting_features
    for f in out.top_drifting_features:
        meta = FEATURE_METADATA_W4[f["feature"]]
        assert f["display_name_vi"] == meta["vi"] and f["display_name_vi"]
        assert f["domain_vi"] == DOMAIN_LABEL_VI[meta["group"]]
    assert hashlib.sha256(service.config.stability_report_path.read_bytes()).hexdigest() == before


def test_label_lag_inputs_match_the_artifact(service) -> None:
    trend = {t["period"]: t for t in service.get_monitoring_stability().temporal_trend}
    assert [trend[m]["warning_count"] for m in ("2020-01", "2020-02", "2020-03")] == [3, 8, 17]
    assert trend["2020-03"]["mean_csi"] == 0.2172 and trend["2020-04"]["rows"] == 4113


def test_all_134_feature_groups_have_a_domain_label() -> None:
    assert len(FEATURE_METADATA_W4) == 134
    assert {m["group"] for m in FEATURE_METADATA_W4.values()} <= set(DOMAIN_LABEL_VI)


@pytest.mark.parametrize("patch", [{"test_rows": 5}, {"reference_split": "VALIDATION"}])
def test_test_rows_guard_still_blocks(service, tmp_path, patch) -> None:
    data = json.loads(service.config.stability_report_path.read_text(encoding="utf-8"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**data, **patch}), encoding="utf-8")
    svc = DecisionSupportService.__new__(DecisionSupportService)
    svc.config = APIConfig(audit_db_path=tmp_path / "a.db", stability_report_path=bad)
    with pytest.raises(SourceUnavailableError):
        svc.get_monitoring_stability()
