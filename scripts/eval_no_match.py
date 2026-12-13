"""No-match detection on constructed negatives (CPU only; reported separately from the official benchmark).

Usage: python scripts/eval_no_match.py --name NAME --train-rerank J --train-verify J --test-rerank J --test-verify J
Negative = the same query with its ground-truth video removed from the candidate list (the moment is then absent
from everything the pipeline looks at). Both conditions use the first 4 candidate videos so that every candidate has
a saved verification result. Score = the chooser's probability for its chosen video, fitted on the training fold.
The constructed negatives are not human-validated: another video may still contain a matching moment.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fit_video_choice import fit, load  # noqa: E402

K = 4


def variants(rerank, verify):
    rows = [json.loads(l) for l in open(rerank)]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for r in rows:
            f.write(json.dumps({**r, "pred": [p for p in r["pred"] if p[0] != r["video_id"]]}) + "\n")
    present, absent = load(rerank, verify, K), load(f.name, verify, K)
    keep = [i for i, q in enumerate(absent) if len(q["vids"]) > 0]
    return [present[i] for i in keep], [absent[i] for i in keep]


def main():
    ap = argparse.ArgumentParser()
    for a in ("name", "train-rerank", "train-verify", "test-rerank", "test-verify"):
        ap.add_argument(f"--{a}", required=True)
    args = ap.parse_args()
    trp, tra = variants(args.train_rerank, args.train_verify)
    tep, tea = variants(args.test_rerank, args.test_verify)
    model = fit(trp + tra)  # candidates of both conditions; labels are "is the right video"
    score = lambda Q: np.array([model.predict_proba(q["X"])[:, 1].max() for q in Q])
    res = {"name": args.name, "candidates_per_query": K, "inputs": vars(args)}
    for split, P, A in (("train_in_sample", trp, tra), ("test", tep, tea)):
        sp, sa = score(P), score(A)
        y = np.r_[np.ones(len(sp)), np.zeros(len(sa))]; s = np.r_[sp, sa]
        correct = np.array([q["y"][int(np.argmax(model.predict_proba(q["X"])[:, 1]))] for q in P])
        out = {"n_present": len(P), "n_absent": len(A),
               "auroc_present_vs_absent": float(roc_auc_score(y, s)), "auprc_present_vs_absent": float(average_precision_score(y, s)),
               "auroc_answerable_vs_absent": float(roc_auc_score(np.r_[np.ones(int(correct.sum())), np.zeros(len(sa))], np.r_[sp[correct], sa])),
               "note": "answerable = present queries whose chosen video is right"}
        if split == "train_in_sample":
            thr = {f: float(np.quantile(sa, 1 - f)) for f in (0.05, 0.1, 0.2)}  # false-accept targets on absent queries
        out["operating_points"] = {str(f): {"threshold": t, "false_accept_rate_absent": float((sa >= t).mean()),
                                            "accept_rate_present": float((sp >= t).mean()),
                                            "accept_rate_answerable": float((sp[correct] >= t).mean())} for f, t in thr.items()}
        res[split] = out
    run = Path("experiments") / f'e6-nomatch-{args.name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True); (run / "metrics.json").write_text(json.dumps(res, indent=2))
    t = res["test"]
    print(f'test: present {t["n_present"]} absent {t["n_absent"]} AUROC present-vs-absent {t["auroc_present_vs_absent"]:.3f} '
          f'AUPRC {t["auprc_present_vs_absent"]:.3f} AUROC answerable-vs-absent {t["auroc_answerable_vs_absent"]:.3f}')
    for f, o in t["operating_points"].items():
        print(f'  target false-accept {f}: test false-accept {o["false_accept_rate_absent"]:.3f}, accepts {o["accept_rate_present"]:.3f} of present, {o["accept_rate_answerable"]:.3f} of answerable')
    print("wrote", run)


if __name__ == "__main__":
    main()
