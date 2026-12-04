"""Decomposition-quality metrics (MoJoFM, c2c coverage, assignment accuracy/F1) and decision metrics
(accuracy, AUROC, ECE, Brier).

A *partition* is ``dict[class, cluster]``. A *clustering* is ``dict[cluster, set[class]]`` and may overlap.

MoJoFM follows Wen & Tzerpos (2004): ``MoJoFM(A, B) = (1 - mno(A, B) / max(mno(*, B))) * 100`` where ``mno`` is
the minimum number of Move and Join operations that turn A into B. ``tests/test_metrics.py`` checks this
implementation against the MoJo jar shipped with the ASE 2024 replication package when Java is available.

c2c coverage follows the ASE 2024 scripts (``calculator/c2c.py``): the share of candidate clusters that have a
reference cluster with ``|X ∩ Y| / max(|X|, |Y|) > threshold``; the study reports thresholds 0.5, 0.33, 0.1.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .reference import Reference, UNCOUNTED

Partition = Mapping[str, str]
UNOBSERVED = "UNOBSERVED"


# ----------------------------------------------------------------------------------------------- MoJo / MoJoFM

def _max_matching(adj: Sequence[Sequence[int]], n_right: int) -> int:
    """Size of a maximum bipartite matching (Kuhn's algorithm). ``adj[i]`` lists right-side nodes of left i."""
    match_right = [-1] * n_right

    def try_augment(i: int, seen: list[bool]) -> bool:
        for j in adj[i]:
            if not seen[j]:
                seen[j] = True
                if match_right[j] == -1 or try_augment(match_right[j], seen):
                    match_right[j] = i
                    return True
        return False

    return sum(try_augment(i, [False] * n_right) for i in range(len(adj)))


def mojo(a: Partition, b: Partition) -> int:
    """Minimum number of Move/Join operations transforming partition ``a`` into ``b`` (same object set)."""
    if set(a) != set(b):
        raise ValueError("partitions must cover the same objects")
    b_ids = {name: j for j, name in enumerate(sorted(set(b.values())))}
    overlaps: dict[str, Counter] = defaultdict(Counter)
    for obj, cluster in a.items():
        overlaps[cluster][b_ids[b[obj]]] += 1

    moves, adj = 0, []
    for cluster in sorted(overlaps):
        counts = overlaps[cluster]
        best = max(counts.values())
        moves += sum(counts.values()) - best
        adj.append([j for j, v in counts.items() if v == best])  # every B cluster this A cluster can be tagged with
    groups = _max_matching(adj, len(b_ids))
    joins = len(adj) - groups
    return moves + joins


def mojo_max(b: Partition) -> int:
    """max over all partitions A of mno(A, b), as in ``MoJo.maxDistanceTo`` of the reference implementation."""
    group_number = 0
    for size in sorted(Counter(b.values()).values()):
        if group_number < size:
            group_number += 1
    return len(b) - group_number


def mojofm(a: Partition, b: Partition) -> float:
    worst = mojo_max(b)
    return 100.0 if worst == 0 else (1 - mojo(a, b) / worst) * 100.0


# ----------------------------------------------------------------------------------------------- c2c coverage

def c2c_coverage(candidate: Mapping[str, Iterable[str]], reference: Mapping[str, Iterable[str]],
                 threshold: float) -> float:
    cand = [set(c) for c in candidate.values() if len(set(c)) > 0]
    ref = [set(r) for r in reference.values() if len(set(r)) > 0]
    if not cand:
        return 0.0
    similar = sum(any(len(x & y) / max(len(x), len(y)) > threshold for y in ref) for x in cand)
    return similar / len(cand) * 100.0


# ----------------------------------------------------------------------------------------------- vs. Reference

def to_clusters(partition: Partition) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for obj, cluster in partition.items():
        out[cluster].add(obj)
    return dict(out)


def complete(partition: Partition, ref: Reference) -> dict[str, str]:
    """Restrict a candidate to the class universe; classes it did not place go to one UNOBSERVED cluster
    (the ASE 2024 scripts do the same before computing MoJoFM and c2c)."""
    return {c: partition.get(c, UNOBSERVED) for c in ref.classes}


def match_services(partition: Partition, ref: Reference) -> dict[str, str]:
    """One-to-one map candidate cluster -> reference service maximising the number of correctly placed
    classes (Hungarian algorithm). Candidate clusters left without a partner are absent from the result."""
    cand = sorted(set(partition.values()))
    services = list(ref.services)
    gain = np.zeros((len(cand), len(services)))
    for c, cluster in partition.items():
        for s in ref.allowed.get(c, ()):
            gain[cand.index(cluster), services.index(s)] += 1
    rows, cols = linear_sum_assignment(-gain)
    return {cand[i]: services[j] for i, j in zip(rows, cols) if gain[i, j] > 0}


def resolve_duplicates(partition: Partition, ref: Reference, mapping: Mapping[str, str]) -> dict[str, str]:
    """Turn the overlapping reference into a partition, in the candidate's favour: a class that may live in
    several services counts as placed in the service its candidate cluster is matched to when that is one of
    the allowed ones; otherwise in its first allowed service. Uncounted classes form their own cluster."""
    out = {}
    for c in ref.classes:
        allowed = sorted(ref.allowed.get(c, ()))
        if not allowed:
            out[c] = UNCOUNTED
        else:
            hit = mapping.get(partition.get(c, UNOBSERVED))
            out[c] = hit if hit in allowed else allowed[0]
    return out


def decomposition_metrics(partition: Partition, ref: Reference) -> dict[str, float]:
    """All decomposition-quality numbers for one candidate against one reference."""
    cand = complete(partition, ref)
    mapping = match_services(cand, ref)

    # (1) MoJoFM on all classes, duplicates resolved in the candidate's favour.
    ref_lenient = resolve_duplicates(cand, ref, mapping)
    # (2) MoJoFM restricted to classes with exactly one correct service (no judgement calls involved).
    unique = ref.unique_classes
    cand_u = {c: cand[c] for c in unique}
    ref_u = {c: next(iter(ref.allowed[c])) for c in unique}

    scored = ref.scored_classes
    correct = {c: mapping.get(cand[c]) in ref.allowed[c] for c in scored}
    f1s = []
    for s in ref.services:
        tp = sum(1 for c in scored if mapping.get(cand[c]) == s and s in ref.allowed[c])
        predicted = sum(1 for c in scored if mapping.get(cand[c]) == s)
        actual = sum(1 for c in scored if s in ref.allowed[c])
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    cand_clusters = to_clusters(cand)
    ref_clusters = ref.clusters(include_uncounted=True)
    return {
        "mojofm": mojofm(cand, ref_lenient),
        "mojofm_unique_only": mojofm(cand_u, ref_u) if unique else float("nan"),
        "c2c_50": c2c_coverage(cand_clusters, ref_clusters, 0.5),
        "c2c_33": c2c_coverage(cand_clusters, ref_clusters, 0.33),
        "c2c_10": c2c_coverage(cand_clusters, ref_clusters, 0.1),
        "assignment_accuracy": sum(correct.values()) / len(scored) if scored else float("nan"),
        "assignment_macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "n_services": len({v for v in cand.values() if v != UNOBSERVED}),
        "n_unplaced": sum(1 for v in cand.values() if v == UNOBSERVED),
    }


# ----------------------------------------------------------------------------------------------- decisions

def expected_calibration_error(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    y, p = np.asarray(labels, dtype=float), np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        mask = bins == k
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def decision_metrics(labels: Sequence[int], probs: Sequence[float], threshold: float = 0.5) -> dict[str, float]:
    """Metrics for binary "does this class belong to this service?" decisions; ``probs`` = P(yes)."""
    from sklearn.metrics import f1_score, roc_auc_score

    y, p = np.asarray(labels, dtype=int), np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float((pred == y).mean()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "ece": expected_calibration_error(y, p),
        "brier": float(np.mean((p - y) ** 2)),
    }
