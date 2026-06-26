from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def recall_at_k(ranked: Sequence[str], target: str, k: int) -> float:
    return float(target in ranked[:k])


def ndcg_at_k(ranked: Sequence[str], target: str, k: int) -> float:
    for idx, item in enumerate(ranked[:k], start=1):
        if item == target:
            return float(1.0 / np.log2(idx + 1))
    return 0.0


def mrr(ranked: Sequence[str], target: str) -> float:
    for idx, item in enumerate(ranked, start=1):
        if item == target:
            return 1.0 / idx
    return 0.0


def aggregate_ranking_metrics(rows: Iterable[dict], ks: Sequence[int] = (5, 10, 20)) -> dict:
    rows = list(rows)
    if not rows:
        return {f"Recall@{k}": 0.0 for k in ks} | {f"NDCG@{k}": 0.0 for k in ks} | {"MRR": 0.0}
    result = {}
    for k in ks:
        result[f"Recall@{k}"] = float(np.mean([row[f"Recall@{k}"] for row in rows]))
        result[f"NDCG@{k}"] = float(np.mean([row[f"NDCG@{k}"] for row in rows]))
    result["MRR"] = float(np.mean([row["MRR"] for row in rows]))
    return result


def evaluate_model(
    model,
    splits: Dict[str, dict],
    all_items: Sequence[str],
    ks: Sequence[int] = (5, 10, 20),
    batch_size: int = 4096,
) -> pd.DataFrame:
    if hasattr(model, "score_all_items"):
        return _evaluate_model_batched(model, splits, all_items, ks, batch_size)
    records: List[dict] = []
    for user_id, split in splits.items():
        history = split["train"]
        target = split["test"]
        seen = set(history)
        candidates = [item for item in all_items if item not in seen]
        if target not in candidates:
            candidates.append(target)
        scores = model.score_user(history, candidates)
        ranked = [item for item, _ in sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)]
        row = {"user_id": user_id, "target": target, "rank": ranked.index(target) + 1 if target in ranked else None}
        for k in ks:
            row[f"Recall@{k}"] = recall_at_k(ranked, target, k)
            row[f"NDCG@{k}"] = ndcg_at_k(ranked, target, k)
        row["MRR"] = mrr(ranked, target)
        row["top10"] = ";".join(ranked[:10])
        records.append(row)
    return pd.DataFrame(records)


def _evaluate_model_batched(
    model,
    splits: Dict[str, dict],
    all_items: Sequence[str],
    ks: Sequence[int],
    batch_size: int,
) -> pd.DataFrame:
    item_to_idx = {item: idx for idx, item in enumerate(all_items)}
    user_ids = list(splits.keys())
    records: List[dict] = []
    for start in range(0, len(user_ids), batch_size):
        chunk_users = user_ids[start : start + batch_size]
        histories = [splits[user_id]["train"] for user_id in chunk_users]
        targets = [splits[user_id]["test"] for user_id in chunk_users]
        scores = model.score_all_items(histories, all_items).astype(np.float32, copy=False)
        for row_idx, history in enumerate(histories):
            for seen in history:
                idx = item_to_idx.get(seen)
                if idx is not None:
                    scores[row_idx, idx] = -np.inf
        for row_idx, user_id in enumerate(chunk_users):
            target = targets[row_idx]
            target_idx = item_to_idx[target]
            target_score = scores[row_idx, target_idx]
            rank = int(np.sum(scores[row_idx] > target_score) + 1)
            top_n = min(max(max(ks), 10), len(all_items))
            top_idx = np.argpartition(-scores[row_idx], top_n - 1)[:top_n]
            top_idx = top_idx[np.argsort(-scores[row_idx, top_idx])]
            ranked_top = [all_items[idx] for idx in top_idx[:10]]
            row = {"user_id": user_id, "target": target, "rank": rank}
            for k in ks:
                row[f"Recall@{k}"] = float(rank <= k)
                row[f"NDCG@{k}"] = float(1.0 / np.log2(rank + 1)) if rank <= k else 0.0
            row["MRR"] = float(1.0 / rank)
            row["top10"] = ";".join(ranked_top)
            records.append(row)
    return pd.DataFrame(records)


def summarize_model_metrics(model_name: str, eval_df: pd.DataFrame, ks: Sequence[int] = (5, 10, 20)) -> dict:
    metrics = aggregate_ranking_metrics(eval_df.to_dict("records"), ks)
    return {"Model": model_name, **metrics}
