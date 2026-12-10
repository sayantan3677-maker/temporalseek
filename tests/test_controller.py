import numpy as np
import pytest

from temporalseek.controller.calibration import (Calibrator, auroc, brier, ece, risk_coverage,
                                                 threshold_for_risk)
from temporalseek.controller.features import FEATURE_NAMES, query_features
from temporalseek.retrieval.search import Moment


def test_features_shape_and_margins():
    preds = [Moment("a", 0, 10, .9), Moment("a", 10, 20, .7), Moment("b", 0, 5, .6)]
    f = dict(zip(FEATURE_NAMES, query_features(preds, "a person opens a door")))
    assert f["margin_1_2"] == pytest.approx(0.2, abs=1e-6)
    assert f["margin_1_10"] == pytest.approx(0.3, abs=1e-6)      # short lists pad with the last score
    assert f["top10_n_videos"] == 2 and f["top10_frac_top1_video"] == pytest.approx(2 / 3)
    assert f["top1_len_s"] == 10 and f["query_n_words"] == 5
    assert query_features([], "x").shape == (len(FEATURE_NAMES),)


def test_reliability_metrics():
    assert brier(np.array([1., 0.]), np.array([1., 0.])) == 0.0
    y = np.array([1, 1, 0, 0]); conf = np.array([.9, .8, .7, .1])
    cov, risk, aurc = risk_coverage(conf, y)
    assert list(risk) == pytest.approx([0, 0, 1 / 3, 0.5]) and cov[-1] == 1.0
    assert threshold_for_risk(conf, y, 0.0) == (pytest.approx(0.8), 0.5)
    assert threshold_for_risk(conf, 1 - y, 0.0) == (float("inf"), 0.0)
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000); yy = (rng.uniform(size=20000) < p).astype(float)
    assert ece(p, yy) < 0.02 and ece(np.clip(p + 0.3, 0, 1), yy) > 0.15


def test_calibrator_recovers_signal_on_heldout():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 3)); p = 1 / (1 + np.exp(-(2 * X[:, 0] - 1)))
    y = (rng.uniform(size=4000) < p).astype(int)
    for iso in (False, True):
        cal = Calibrator(isotonic=iso).fit(X[:2000], y[:2000])
        q = cal.predict(X[2000:])
        assert ece(q, y[2000:].astype(float)) < 0.05 and auroc(q, y[2000:]) > 0.8
