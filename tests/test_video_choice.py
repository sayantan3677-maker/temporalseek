"""The video chooser must not learn the label from which videos a verification file happens to contain."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fit_video_choice as F  # noqa: E402
import fit_video_choice_combined as C  # noqa: E402

P_YES = {"a": 0.9, "b": 0.2, "c": 0.6, "d": 0.4}


def _write(path, rec):
    path.write_text(json.dumps({"qid": "q", **rec}) + "\n")
    return str(path)


def _list(path, order):
    return _write(path, {"pred": [[v, 0.0, 10.0, 1.0 - 0.1 * i] for i, v in enumerate(order)]})


def _verify(path, gt, cands):
    """As run_grounding_api.py writes it: the ground-truth video first, then the candidates."""
    return _write(path, {"video_id": gt, "gt": [0.0, 5.0], "spans": {v: {"span": [0.0, 5.0], "p_yes": P_YES[v]} for v in dict.fromkeys([gt, *cands])}})


def _features(tmp_path, gt, verify2_list):
    """Second pass run on the old list's top 2 (a, b); the new list starts with c and d."""
    old, new = _list(tmp_path / "old", "abcd"), _list(tmp_path / "new", "cdab")
    Q = F.load(_list(tmp_path / "cands", "cdab"), _verify(tmp_path / "v1", gt, "cdab"), 4)
    return C.add(Q, new, _verify(tmp_path / "v2", gt, "ab"), 2, {"old": old, "new": new, None: None}[verify2_list])[0]


def test_features_do_not_depend_on_which_video_is_right(tmp_path):
    X = {gt: _features(tmp_path, gt, "old")["X"] for gt in "abcd"}
    for gt in "bcd":
        np.testing.assert_array_equal(X[gt], X["a"])
    missing = (F.FEATS + C.EXTRA).index("p_yes2_missing")
    assert X["c"][:, missing].tolist() == [1.0, 1.0, 0.0, 0.0]      # c and d were never candidates of the second pass


@pytest.mark.parametrize("wrong", [None, "new"])
def test_second_pass_with_another_candidate_list_is_refused(tmp_path, wrong):
    with pytest.raises(ValueError, match="another candidate list"):
        _features(tmp_path, "c", wrong)


def test_first_pass_must_cover_every_candidate(tmp_path):
    cands = _list(tmp_path / "cands", "abcd")
    assert len(F.load(cands, _verify(tmp_path / "ok", "c", "abcd"), 4)) == 1
    with pytest.raises(ValueError, match="another candidate list"):
        F.load(cands, _verify(tmp_path / "short", "d", "ab"), 4)      # verified to depth 2, read to depth 4
