import os
import random
import shutil
import subprocess

import pytest

from decomp_verify.metrics import (c2c_coverage, decision_metrics, decomposition_metrics,
                                   expected_calibration_error, mojo, mojo_max, mojofm)
from decomp_verify.reference import load_reference


def test_mojo_identical_is_zero():
    a = {"x": "1", "y": "1", "z": "2"}
    assert mojo(a, a) == 0
    assert mojofm(a, a) == 100.0


def test_mojo_ignores_cluster_names():
    a = {"x": "p", "y": "p", "z": "q"}
    b = {"x": "1", "y": "1", "z": "2"}
    assert mojo(a, b) == 0


def test_mojo_singletons_need_joins():
    a = {c: c for c in "abcdef"}
    b = {c: "one" for c in "abcdef"}
    assert mojo(a, b) == 5  # five joins
    assert mojo_max(b) == 5
    assert mojofm(a, b) == 0.0


def test_mojo_single_move():
    a = {"a": "1", "b": "1", "c": "1", "d": "2", "e": "2"}
    b = {"a": "1", "b": "1", "c": "2", "d": "2", "e": "2"}
    assert mojo(a, b) == 1


def test_mojo_split_cluster_needs_moves_to_new_cluster():
    a = {c: "all" for c in "abcd"}
    b = {"a": "1", "b": "1", "c": "2", "d": "2"}
    assert mojo(a, b) == 2


def _write_rsf(path, partition):
    path.write_text("\n".join(f"contain {cluster} {obj}" for obj, cluster in sorted(partition.items())) + "\n")


@pytest.mark.skipif(not os.environ.get("MOJO_JAR") or not shutil.which("java"),
                    reason="set MOJO_JAR to MoJo-1.0-SNAPSHOT.jar from the ASE 2024 replication package")
def test_mojofm_matches_reference_implementation(tmp_path):
    rng = random.Random(7)
    for trial in range(200):
        n = rng.randint(2, 40)
        objects = [f"o{i}" for i in range(n)]
        a = {o: f"a{rng.randint(0, rng.randint(1, 8))}" for o in objects}
        b = {o: f"b{rng.randint(0, rng.randint(1, 8))}" for o in objects}
        _write_rsf(tmp_path / "a.rsf", a)
        _write_rsf(tmp_path / "b.rsf", b)
        out = subprocess.run(["java", "-cp", os.environ["MOJO_JAR"], "mojo.MoJo", str(tmp_path / "a.rsf"),
                              str(tmp_path / "b.rsf"), "-fm"], capture_output=True, text=True, check=True)
        assert float(out.stdout.strip()) == pytest.approx(mojofm(a, b), abs=0.01), (trial, a, b)


def test_c2c_coverage():
    cand = {"x": {"a", "b", "c"}, "y": {"d"}}
    ref = {"1": {"a", "b"}, "2": {"c", "d"}}
    assert c2c_coverage(cand, ref, 0.5) == 50.0  # x overlaps "1" by 2/3; y overlaps "2" by exactly 1/2 (not >)
    assert c2c_coverage(cand, ref, 0.33) == 100.0


def test_reference_scores_itself_perfectly():
    for app in ("jpetstore", "spring-petclinic", "partsunlimited", "demo"):
        ref = load_reference(app)
        partition = {c: sorted(ref.allowed[c])[0] for c in ref.scored_classes}
        metrics = decomposition_metrics(partition, ref)
        assert metrics["assignment_accuracy"] == 1.0
        assert metrics["mojofm_unique_only"] == 100.0
        assert metrics["mojofm"] == 100.0


def test_one_big_service_scores_poorly():
    ref = load_reference("jpetstore")
    metrics = decomposition_metrics({c: "everything" for c in ref.classes}, ref)
    assert metrics["assignment_accuracy"] < 0.6
    assert metrics["mojofm_unique_only"] < 60


def test_decision_metrics():
    labels = [1, 1, 0, 0]
    perfect = decision_metrics(labels, [0.9, 0.8, 0.2, 0.1])
    assert perfect["accuracy"] == 1.0 and perfect["auroc"] == 1.0
    assert expected_calibration_error([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]) == 0.0
    assert expected_calibration_error([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0]) == 1.0


# ---- exhaustive check of mojo() and mojo_max() against brute-force search on every partition of <= 6 objects

def _canonical(labels):
    seen = {}
    return tuple(seen.setdefault(x, len(seen)) for x in labels)


def _all_partitions(n):
    def rec(prefix, k):
        if len(prefix) == n:
            yield tuple(prefix)
            return
        for label in range(k + 1):
            yield from rec(prefix + [label], max(k, label + 1))
    return list(rec([], 0))


def _neighbours(p):
    k = max(p) + 1
    out = set()
    for i in range(len(p)):  # Move: one object to another cluster or to a new one
        for target in range(k + 1):
            if target != p[i]:
                out.add(_canonical(p[:i] + (target,) + p[i + 1:]))
    for x in range(k):  # Join: merge two clusters
        for y in range(x + 1, k):
            out.add(_canonical(tuple(x if v == y else v for v in p)))
    out.discard(p)
    return out


def _bfs(start):
    dist, frontier = {start: 0}, [start]
    while frontier:
        nxt = []
        for p in frontier:
            for q in _neighbours(p):
                if q not in dist:
                    dist[q] = dist[p] + 1
                    nxt.append(q)
        frontier = nxt
    return dist


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_mojo_equals_shortest_move_join_sequence(n):
    partitions = _all_partitions(n)
    names = [f"o{i}" for i in range(n)]
    worst = {b: 0 for b in partitions}
    for a in partitions:
        dist = _bfs(a)
        for b in partitions:
            pa, pb = dict(zip(names, map(str, a))), dict(zip(names, map(str, b)))
            assert mojo(pa, pb) == dist[b], (a, b)
            worst[b] = max(worst[b], dist[b])
    for b in partitions:
        assert mojo_max(dict(zip(names, map(str, b)))) == worst[b], b
