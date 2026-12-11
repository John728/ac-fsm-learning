"""The shipped follow-up must contain all measured records and matching artifacts."""

import hashlib
import json

from revision.followup_artifacts import verify
from revision.joint_followup import OUT, ROOT


def test_complete_followup_bundle_and_artifact_hashes():
    result = verify()
    assert result["runs"] == 111
    assert result["tasks"] == {"r31": 45, "lexical": 66}
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["verification"] == result
    assert manifest["pyac_working_tree_clean"]
    for group in ["artifact_sha256", "current_source_sha256", "input_sha256"]:
        for name, expected in manifest[group].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, (
                name
            )
