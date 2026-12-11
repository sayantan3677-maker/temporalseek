from temporalseek.evaluation.verified import Query, corpus_video_ids, select_fold


def _queries(n_videos=20, per_video=3):
    return [Query(f"{v}#{i}", "t", f"v{v:02d}", 0.0, 1.0, 10.0) for v in range(n_videos) for i in range(per_video)]


def test_no_fold_is_identity():
    q = _queries()
    assert select_fold(q, {"name": "x", "split": "train"}) is q


def test_folds_are_disjoint_deterministic_and_keep_all_queries_of_a_video():
    q = _queries()
    a = select_fold(q, {"fold": {"n_videos": 5, "seed": 0, "index": 0}})
    b = select_fold(q, {"fold": {"n_videos": 5, "seed": 0, "index": 1}})
    va, vb = set(corpus_video_ids(a)), set(corpus_video_ids(b))
    assert len(va) == len(vb) == 5 and not va & vb
    assert len(a) == len(b) == 15
    assert [x.qid for x in a] == [x.qid for x in select_fold(q, {"fold": {"n_videos": 5, "seed": 0, "index": 0}})]
