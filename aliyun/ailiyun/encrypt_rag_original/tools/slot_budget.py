#!/usr/bin/env python3
"""Deterministic B-slot candidate budgeting (paper Eq. vp-budget).

The recovered original implementation sends *all* chunks of the selected leaf
clusters to the client for reranking and only truncates after reranking.  The
paper instead fixes the cloud response to B slots:

    b_q = min(B, |R|)
    C_q = first b_q real candidates + (B - b_q) dummy slots

This module implements that slot-budget primitive for the planned corrected
variant.  Integration point: call ``candidates_from_selected_clusters`` (or
``budget_candidate_slots``) on the resolved candidate list *before* passing the
response to ``ClientSideReranker.decrypt_and_rerank``.
"""
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Sequence


@dataclass
class BudgetResult:
    real_slots: List[Any] = field(default_factory=list)
    dummies: List[dict] = field(default_factory=list)
    total_slots: int = 0
    b_q: int = 0
    B: int = 0

    @property
    def slots(self) -> List[Any]:
        return self.real_slots + self.dummies

    @property
    def dummy_count(self) -> int:
        return len(self.dummies)


def make_dummy_slot(index: int = 0) -> dict:
    return {"chunk_id": None, "content": None, "dummy": True, "slot_index": index}


def budget_candidate_slots(candidates: Iterable[Any], B: int = 200) -> BudgetResult:
    """Keep first min(B, |candidates|) real candidates and pad to B dummies."""
    if B < 0:
        raise ValueError("B must be >= 0")
    items = list(candidates)
    b_q = min(B, len(items))
    real = items[:b_q]
    dummies = [make_dummy_slot(i) for i in range(B - b_q)]
    return BudgetResult(real_slots=real, dummies=dummies, total_slots=B, b_q=b_q, B=B)


def truncate_cluster_chunks_to_budget(encrypted_clusters: Sequence[dict], B: int = 200):
    """Truncate `chunks` across selected cluster dicts to at most B real candidates.

    Preserves cluster order and chunk order inside each cluster.  Returns
    (new_clusters, info) where info has real_count / dummy_count / total_slots.
    Dummy slots are counted for protocol bookkeeping but not appended as chunks
    (the client discards dummies before verification/reranking).
    """
    if B < 0:
        raise ValueError("B must be >= 0")
    out = []
    remaining = B
    real = 0
    for cluster in encrypted_clusters:
        if remaining <= 0:
            break
        chunks = cluster.get("chunks") or []
        if not chunks:
            continue
        keep = chunks[:remaining]
        c = dict(cluster)
        c["chunks"] = keep
        out.append(c)
        real += len(keep)
        remaining -= len(keep)
    return out, {"real_count": real, "dummy_count": max(0, B - real), "total_slots": B}


def candidates_from_selected_clusters(clusters_map: dict, selected_cluster_ids: Sequence[int],
                                      B: int = 200) -> BudgetResult:
    """Resolve candidates from selected leaf buckets in deterministic order.

    Order: selected_cluster_ids order, then record order within each bucket.
    Stops as soon as B real candidates have been collected.
    """
    resolved: List[Any] = []
    for cid in selected_cluster_ids:
        for item in clusters_map.get(cid, []):
            resolved.append(item)
            if len(resolved) >= B:
                return budget_candidate_slots(resolved, B)
    return budget_candidate_slots(resolved, B)
