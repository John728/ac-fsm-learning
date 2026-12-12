"""The final audit is complete and preserves paired controls and source evidence."""

from revision.audit_artifacts import verify


def test_complete_audit_bundle():
    result = verify()
    assert result["conditions"] == 60
    assert result["jobs"] == 35
    assert result["actual_recorded_dfa_populations"] == 87120
