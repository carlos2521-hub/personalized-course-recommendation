from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import course_concept_map, iter_train_sequences


class BaseScorer:
    name = "Base"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        return np.vstack([self.score_user(history, all_items) for history in histories]).astype(np.float32)


class PopularityScorer(BaseScorer):
    name = "PopRec"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        counts = {item: 0.0 for item in courses["course_id"].astype(str)}
        for seq in iter_train_sequences(splits):
            for item in seq:
                counts[item] = counts.get(item, 0.0) + 1.0
        self.scores = counts
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        return np.array([self.scores.get(item, 0.0) for item in candidates], dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        row = np.array([self.scores.get(item, 0.0) for item in all_items], dtype=np.float32)
        return np.tile(row, (len(histories), 1))


class ItemKNNScorer(BaseScorer):
    name = "ItemKNN"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        self.items = courses["course_id"].astype(str).tolist()
        self.item_to_idx = {item: idx for idx, item in enumerate(self.items)}
        n = len(self.items)
        cooc = np.zeros((n, n), dtype=np.float32)
        freq = np.zeros(n, dtype=np.float32)
        for seq in iter_train_sequences(splits):
            unique = list(dict.fromkeys(seq))
            for item in unique:
                freq[self.item_to_idx[item]] += 1.0
            for i, left in enumerate(unique):
                li = self.item_to_idx[left]
                for right in unique[i + 1 :]:
                    ri = self.item_to_idx[right]
                    cooc[li, ri] += 1.0
                    cooc[ri, li] += 1.0
        denom = np.sqrt(np.outer(freq + 1e-6, freq + 1e-6))
        self.sim = cooc / denom
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        history_idx = [self.item_to_idx[item] for item in history if item in self.item_to_idx]
        scores = []
        for item in candidates:
            idx = self.item_to_idx.get(item)
            if idx is None or not history_idx:
                scores.append(0.0)
            else:
                scores.append(float(np.mean(self.sim[idx, history_idx])))
        return np.array(scores, dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        rows = []
        order = [self.item_to_idx[item] for item in all_items]
        for history in histories:
            history_idx = [self.item_to_idx[item] for item in history if item in self.item_to_idx]
            if not history_idx:
                rows.append(np.zeros(len(all_items), dtype=np.float32))
            else:
                rows.append(self.sim[np.ix_(order, history_idx)].mean(axis=1).astype(np.float32))
        return np.vstack(rows)


class MarkovChainScorer(BaseScorer):
    name = "MC"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        self.items = courses["course_id"].astype(str).tolist()
        self.item_to_idx = {item: idx for idx, item in enumerate(self.items)}
        n = len(self.items)
        trans = np.zeros((n, n), dtype=np.float32)
        for seq in iter_train_sequences(splits):
            for left, right in zip(seq[:-1], seq[1:]):
                trans[self.item_to_idx[left], self.item_to_idx[right]] += 1.0
        row_sum = trans.sum(axis=1, keepdims=True)
        self.trans = np.divide(trans, row_sum, out=np.zeros_like(trans), where=row_sum > 0)
        self.pop = PopularityScorer().fit(interactions, courses, kg_edges, splits)
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        if not history or history[-1] not in self.item_to_idx:
            return self.pop.score_user(history, candidates)
        last_idx = self.item_to_idx[history[-1]]
        scores = []
        for item in candidates:
            idx = self.item_to_idx.get(item)
            scores.append(float(self.trans[last_idx, idx]) if idx is not None else 0.0)
        return np.array(scores, dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        order = [self.item_to_idx[item] for item in all_items]
        pop_row = self.pop.score_user([], all_items)
        rows = []
        for history in histories:
            if not history or history[-1] not in self.item_to_idx:
                rows.append(pop_row)
            else:
                rows.append(self.trans[self.item_to_idx[history[-1]], order].astype(np.float32))
        return np.vstack(rows)


class SessionGraphScorer(BaseScorer):
    name = "SR-GNN-lite"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        self.items = courses["course_id"].astype(str).tolist()
        self.item_to_idx = {item: idx for idx, item in enumerate(self.items)}
        n = len(self.items)
        directed = np.zeros((n, n), dtype=np.float32)
        undirected = np.zeros((n, n), dtype=np.float32)
        for seq in iter_train_sequences(splits):
            for distance, weight in [(1, 1.0), (2, 0.45), (3, 0.25)]:
                for left, right in zip(seq[:-distance], seq[distance:]):
                    if left in self.item_to_idx and right in self.item_to_idx:
                        li, ri = self.item_to_idx[left], self.item_to_idx[right]
                        directed[li, ri] += weight
                        undirected[li, ri] += weight
                        undirected[ri, li] += weight * 0.6
        row_sum = directed.sum(axis=1, keepdims=True)
        self.directed = np.divide(directed, row_sum, out=np.zeros_like(directed), where=row_sum > 0)
        deg = undirected.sum(axis=1, keepdims=True)
        self.session_graph = np.divide(undirected, deg, out=np.zeros_like(undirected), where=deg > 0)
        self.pop = PopularityScorer().fit(interactions, courses, kg_edges, splits)
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        history_idx = [self.item_to_idx[item] for item in history[-5:] if item in self.item_to_idx]
        pop_scores = _zscore(self.pop.score_user(history, candidates))
        if not history_idx:
            return pop_scores
        recency = np.linspace(0.45, 1.0, len(history_idx), dtype=np.float32)
        scores = []
        last_idx = history_idx[-1]
        for item, pop in zip(candidates, pop_scores):
            idx = self.item_to_idx.get(item)
            if idx is None:
                scores.append(float(pop))
                continue
            transition = float(self.directed[last_idx, idx])
            graph_signal = float(np.average(self.session_graph[history_idx, idx], weights=recency))
            scores.append(1.4 * transition + graph_signal + 0.06 * float(pop))
        return np.array(scores, dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        order = [self.item_to_idx[item] for item in all_items]
        pop_scores = _zscore(self.pop.score_user([], all_items))
        rows = []
        for history in histories:
            history_idx = [self.item_to_idx[item] for item in history[-5:] if item in self.item_to_idx]
            if not history_idx:
                rows.append(pop_scores)
                continue
            recency = np.linspace(0.45, 1.0, len(history_idx), dtype=np.float32)
            last_idx = history_idx[-1]
            transition = self.directed[last_idx, order]
            graph_signal = np.average(self.session_graph[np.ix_(history_idx, order)], axis=0, weights=recency)
            rows.append((1.4 * transition + graph_signal + 0.06 * pop_scores).astype(np.float32))
        return np.vstack(rows)


class GraphKGLiteScorer(BaseScorer):
    name = "LightGCN-KG-lite"

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        self.items = courses["course_id"].astype(str).tolist()
        self.item_to_idx = {item: idx for idx, item in enumerate(self.items)}
        n = len(self.items)
        adj = np.zeros((n, n), dtype=np.float32)

        attr_to_courses: Dict[tuple, List[str]] = {}
        for edge in kg_edges.itertuples(index=False):
            src_id, dst_id = str(edge.src_id), str(edge.dst_id)
            if edge.src_type == "course" and edge.dst_type == "course":
                if src_id in self.item_to_idx and dst_id in self.item_to_idx:
                    adj[self.item_to_idx[src_id], self.item_to_idx[dst_id]] += float(edge.weight)
            if edge.src_type == "course" and edge.dst_type != "course":
                attr_to_courses.setdefault((edge.relation, dst_id), []).append(src_id)

        for (_, _), course_ids in attr_to_courses.items():
            unique = [cid for cid in dict.fromkeys(course_ids) if cid in self.item_to_idx]
            for i, left in enumerate(unique):
                for right in unique[i + 1 :]:
                    li, ri = self.item_to_idx[left], self.item_to_idx[right]
                    adj[li, ri] += 0.18
                    adj[ri, li] += 0.18

        degree = adj.sum(axis=1, keepdims=True)
        self.sim = np.divide(adj, degree, out=np.zeros_like(adj), where=degree > 0)
        self.pop = PopularityScorer().fit(interactions, courses, kg_edges, splits)
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        history_idx = [self.item_to_idx[item] for item in history[-8:] if item in self.item_to_idx]
        pop_scores = self.pop.score_user(history, candidates)
        if not history_idx:
            return pop_scores
        scores = []
        for item, pop in zip(candidates, pop_scores):
            idx = self.item_to_idx.get(item)
            kg_score = float(np.mean(self.sim[history_idx, idx])) if idx is not None else 0.0
            scores.append(kg_score + 0.02 * float(pop))
        return np.array(scores, dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        order = [self.item_to_idx[item] for item in all_items]
        pop_scores = self.pop.score_user([], all_items)
        rows = []
        for history in histories:
            history_idx = [self.item_to_idx[item] for item in history[-8:] if item in self.item_to_idx]
            if not history_idx:
                rows.append(pop_scores)
            else:
                kg_scores = self.sim[np.ix_(history_idx, order)].mean(axis=0)
                rows.append((kg_scores + 0.02 * pop_scores).astype(np.float32))
        return np.vstack(rows)


class _GRURec(nn.Module):
    def __init__(self, n_items: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, n_items + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))
        hidden, _ = self.gru(emb)
        lengths = (x != 0).sum(dim=1).clamp(min=1) - 1
        last = hidden[torch.arange(x.shape[0], device=x.device), lengths]
        return self.output(last)


class _SASRec(nn.Module):
    def __init__(self, n_items: int, hidden_dim: int, max_len: int, dropout: float = 0.2):
        super().__init__()
        self.item_embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, n_items + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand_as(x)
        emb = self.item_embedding(x) + self.pos_embedding(positions)
        emb = self.dropout(emb)
        pad_mask = x == 0
        encoded = self.encoder(emb, src_key_padding_mask=pad_mask)
        lengths = (x != 0).sum(dim=1).clamp(min=1) - 1
        last = encoded[torch.arange(x.shape[0], device=x.device), lengths]
        return self.output(last)


@dataclass
class TorchTrainStats:
    train_time_sec: float
    n_params: int
    last_loss: float


class TorchSequenceScorer(BaseScorer):
    def __init__(
        self,
        model_kind: str,
        hidden_dim: int = 32,
        max_len: int = 20,
        epochs: int = 4,
        seed: int = 2026,
        dropout: float = 0.2,
        all_prefixes: bool = False,
    ):
        self.model_kind = model_kind
        self.name = "GRU4Rec-lite" if model_kind == "gru" else "SASRec-lite"
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.epochs = epochs
        self.seed = seed
        self.dropout = dropout
        self.all_prefixes = all_prefixes

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.items = courses["course_id"].astype(str).tolist()
        self.item_to_idx = {item: idx + 1 for idx, item in enumerate(self.items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        x, y = self._training_tensors(splits)
        n_items = len(self.items)
        if self.model_kind == "gru":
            self.model = _GRURec(n_items, self.hidden_dim, self.dropout)
        else:
            self.model = _SASRec(n_items, self.hidden_dim, self.max_len, self.dropout)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.004, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        start = perf_counter()
        last_loss = 0.0
        self.model.train()
        for _ in range(self.epochs):
            losses = []
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            last_loss = float(np.mean(losses)) if losses else 0.0
        train_time = perf_counter() - start
        self.stats = TorchTrainStats(
            train_time_sec=train_time,
            n_params=sum(p.numel() for p in self.model.parameters()),
            last_loss=last_loss,
        )
        self.model.eval()
        return self

    def _training_tensors(self, splits: Dict[str, dict]) -> tuple[torch.Tensor, torch.Tensor]:
        sequences: List[List[int]] = []
        targets: List[int] = []
        for seq in iter_train_sequences(splits):
            indexed = [self.item_to_idx[item] for item in seq if item in self.item_to_idx]
            if len(indexed) < 2:
                continue
            if self.all_prefixes:
                ends = range(1, len(indexed))
            else:
                ends = [len(indexed) - 1]
            for end in ends:
                prefix = indexed[:end][-self.max_len :]
                padded = [0] * (self.max_len - len(prefix)) + prefix
                sequences.append(padded)
                targets.append(indexed[end])
        if not sequences:
            sequences = [[0] * self.max_len]
            targets = [0]
        return torch.tensor(sequences, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        indexed = [self.item_to_idx[item] for item in history if item in self.item_to_idx][-self.max_len :]
        padded = [0] * (self.max_len - len(indexed)) + indexed
        x = torch.tensor([padded], dtype=torch.long)
        with torch.no_grad():
            logits = self.model(x).squeeze(0).detach().cpu().numpy()
        return np.array([float(logits[self.item_to_idx.get(item, 0)]) for item in candidates], dtype=np.float32)

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        rows = []
        for history in histories:
            indexed = [self.item_to_idx[item] for item in history if item in self.item_to_idx][-self.max_len :]
            padded = [0] * (self.max_len - len(indexed)) + indexed
            rows.append(padded)
        x = torch.tensor(rows, dtype=torch.long)
        with torch.no_grad():
            logits = self.model(x).detach().cpu().numpy()
        order = [self.item_to_idx[item] for item in all_items]
        return logits[:, order].astype(np.float32)


class KGSASRecLiteScorer(BaseScorer):
    name = "KG-SASRec-lite"

    def __init__(
        self,
        hidden_dim: int = 32,
        max_len: int = 20,
        epochs: int = 4,
        seed: int = 2026,
        kg_alpha: float = 0.35,
        stage_gate: bool = True,
        dropout: float = 0.2,
    ):
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.epochs = epochs
        self.seed = seed
        self.kg_alpha = kg_alpha
        self.stage_gate = stage_gate
        self.dropout = dropout

    def fit(self, interactions: pd.DataFrame, courses: pd.DataFrame, kg_edges: pd.DataFrame, splits: Dict[str, dict]):
        self.sequence = TorchSequenceScorer(
            "sasrec",
            hidden_dim=self.hidden_dim,
            max_len=self.max_len,
            epochs=self.epochs,
            seed=self.seed,
            dropout=self.dropout,
        ).fit(interactions, courses, kg_edges, splits)
        self.graph = GraphKGLiteScorer().fit(interactions, courses, kg_edges, splits)
        self.concepts = course_concept_map(courses)
        self.stats = self.sequence.stats
        return self

    def score_user(self, history: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        seq_scores = _zscore(self.sequence.score_user(history, candidates))
        kg_scores = _zscore(self.graph.score_user(history, candidates))
        alpha = self._dynamic_alpha(history) if self.stage_gate else self.kg_alpha
        return (1.0 - alpha) * seq_scores + alpha * kg_scores

    def score_all_items(self, histories: Sequence[Sequence[str]], all_items: Sequence[str]) -> np.ndarray:
        seq_scores = _row_zscore(self.sequence.score_all_items(histories, all_items))
        kg_scores = _row_zscore(self.graph.score_all_items(histories, all_items))
        alphas = np.array(
            [self._dynamic_alpha(history) if self.stage_gate else self.kg_alpha for history in histories],
            dtype=np.float32,
        )[:, None]
        return ((1.0 - alphas) * seq_scores + alphas * kg_scores).astype(np.float32)

    def _dynamic_alpha(self, history: Sequence[str]) -> float:
        if len(history) < 2:
            return self.kg_alpha
        previous = set()
        for item in history[:-1]:
            previous |= self.concepts.get(item, set())
        current = self.concepts.get(history[-1], set())
        if not current:
            return self.kg_alpha
        jaccard = len(previous & current) / max(len(previous | current), 1)
        deepen = len(previous & current) / max(len(current), 1)
        explore = 1.0 - jaccard
        gate = 1.0 / (1.0 + np.exp(-(1.8 * explore - 1.2 * deepen)))
        return float(np.clip(self.kg_alpha * (0.7 + 0.8 * gate), 0.05, 0.85))

    def stage_gate_value(self, history: Sequence[str]) -> float:
        return self._dynamic_alpha(history)


def _zscore(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    std = float(values.std())
    if std < 1e-8:
        return values - values.mean()
    return (values - values.mean()) / std


def _row_zscore(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    return np.divide(values - mean, std, out=np.zeros_like(values), where=std > 1e-8)
