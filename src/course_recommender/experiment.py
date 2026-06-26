from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch

from .data import (
    DatasetBundle,
    course_concept_map,
    leave_one_out_split,
    load_dataset,
    load_mooccube_full,
    sequence_lengths,
    sparsity,
)
from .metrics import evaluate_model, summarize_model_metrics
from .models import (
    GraphKGLiteScorer,
    ItemKNNScorer,
    KGSASRecLiteScorer,
    MarkovChainScorer,
    PopularityScorer,
    SessionGraphScorer,
    TorchSequenceScorer,
)
from .visualize import save_all_figures


@dataclass
class ExperimentConfig:
    seed: int = 2026
    max_seq_len: int = 50
    hidden_dim: int = 64
    gru_epochs: int = 8
    sasrec_epochs: int = 8
    kg_alpha: float = 0.35
    top_k: tuple[int, int, int] = (5, 10, 20)
    min_sequence_for_prediction: int = 3
    dropout: float = 0.2


class FusionWrapper:
    name = "KG-SASRec"

    def __init__(self, sequence, graph, concepts, kg_alpha: float, stage_gate: bool, name: str = "KG-SASRec"):
        self.sequence = sequence
        self.graph = graph
        self.concepts = concepts
        self.kg_alpha = kg_alpha
        self.stage_gate = stage_gate
        self.name = name
        self.stats = getattr(sequence, "stats", None)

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


def run_full_experiment(
    output_dir: Path,
    config: ExperimentConfig,
    data_dir: Path | None = None,
    mooccube_raw: Path | None = None,
) -> Dict[str, pd.DataFrame]:
    set_seed(config.seed)
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    logs_dir = output_dir / "logs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if mooccube_raw:
        print(f"[1/8] Loading official MOOCCube from {mooccube_raw} ...", flush=True)
        bundle = load_mooccube_full(mooccube_raw, cache_dir=Path("data/processed/mooccube_full"))
    elif data_dir:
        print(f"[1/8] Loading prepared CSV from {data_dir} ...", flush=True)
        bundle = load_dataset(data_dir)
    else:
        raise ValueError("Use --mooccube-raw for the official full MOOCCube data or --data-dir for prepared CSV files.")

    bundle = _deduplicate_interactions(bundle)
    splits_all = leave_one_out_split(bundle.interactions)
    splits = {
        user_id: split
        for user_id, split in splits_all.items()
        if len(split["full"]) >= config.min_sequence_for_prediction
    }
    all_items = bundle.courses["course_id"].astype(str).tolist()
    concepts = course_concept_map(bundle.courses)

    dataset_stats = build_dataset_stats(bundle, splits)
    kg_stats = build_kg_stats(bundle)
    dataset_stats.to_csv(tables_dir / "dataset_stats.csv", index=False)
    kg_stats.to_csv(tables_dir / "kg_stats.csv", index=False)

    print(f"[2/8] Fitting models on {len(splits)} evaluable users and {len(all_items)} courses ...", flush=True)
    models, fit_stats = fit_models(bundle, splits, config)
    evals: Dict[str, pd.DataFrame] = {}
    main_rows: List[dict] = []
    print("[3/8] Running main model comparison ...", flush=True)
    for label, model in models.items():
        print(f"  evaluating {label}", flush=True)
        eval_df = evaluate_model(model, splits, all_items, config.top_k)
        evals[label] = eval_df
        main_rows.append(summarize_model_metrics(label, eval_df, config.top_k))

    main_table = pd.DataFrame(main_rows)
    main_table = main_table.sort_values("NDCG@10", ascending=False)
    main_table.to_csv(tables_dir / "main_comparison.csv", index=False)

    print("[4/8] Running ablation experiments ...", flush=True)
    ablation_table, ablation_evals = build_ablation(bundle, splits, all_items, models["SASRec"], models["LightGCN-KG"], concepts, config)
    ablation_table.to_csv(tables_dir / "ablation.csv", index=False)

    print("[5/8] Running grouped analyses ...", flush=True)
    tail_table = build_tail_analysis(evals, splits, bundle.interactions, config)
    tail_table.to_csv(tables_dir / "tail_analysis.csv", index=False)

    history_table = build_history_length_analysis(evals, splits, config)
    history_table.to_csv(tables_dir / "history_length_analysis.csv", index=False)

    stage_table, stage_gate_values = build_stage_analysis(evals, splits, concepts, config, models["KG-SASRec"])
    stage_table.to_csv(tables_dir / "stage_analysis.csv", index=False)
    stage_gate_values.to_csv(tables_dir / "stage_gate_values.csv", index=False)

    print("[6/8] Running sensitivity analysis ...", flush=True)
    sensitivity_table = build_sensitivity(bundle, splits, all_items, models["SASRec"], models["LightGCN-KG"], concepts, config)
    sensitivity_table.to_csv(tables_dir / "sensitivity.csv", index=False)

    efficiency_table = build_efficiency(main_table, fit_stats)
    efficiency_table.to_csv(tables_dir / "efficiency.csv", index=False)

    case_table = build_interpretability_cases(bundle.courses, concepts, evals["KG-SASRec"], splits)
    case_table.to_csv(tables_dir / "interpretability_cases.csv", index=False)

    print("[7/8] Rendering tables and figures ...", flush=True)
    save_all_figures(
        output_dir,
        bundle.interactions,
        bundle.courses,
        bundle.kg_edges,
        main_table,
        ablation_table,
        tail_table,
        sensitivity_table,
        efficiency_table,
        stage_gate_values,
        case_table,
    )

    manifest = {
        "source": bundle.source_name,
        "seed": config.seed,
        "full_data": True,
        "users_all": int(bundle.interactions["user_id"].nunique()),
        "users_evaluable": int(len(splits)),
        "courses": int(bundle.courses["course_id"].nunique()),
        "interactions": int(len(bundle.interactions)),
        "hidden_dim": int(config.hidden_dim),
        "max_seq_len": int(config.max_seq_len),
        "gru_epochs": int(config.gru_epochs),
        "sasrec_epochs": int(config.sasrec_epochs),
        "kg_alpha": float(config.kg_alpha),
        "note": "No user/course sampling was used. Users with fewer than 3 courses cannot support leave-one-out next-course prediction.",
    }
    (logs_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[8/8] Experiment complete.", flush=True)

    return {
        "dataset_stats": dataset_stats,
        "kg_stats": kg_stats,
        "main_comparison": main_table,
        "ablation": ablation_table,
        "tail_analysis": tail_table,
        "history_length_analysis": history_table,
        "stage_analysis": stage_table,
        "sensitivity": sensitivity_table,
        "efficiency": efficiency_table,
        "interpretability_cases": case_table,
    }


def fit_models(bundle: DatasetBundle, splits: Dict[str, dict], config: ExperimentConfig):
    fit_stats: Dict[str, dict] = {}

    def timed(label: str, model):
        print(f"  fitting {label}", flush=True)
        start = perf_counter()
        model.fit(bundle.interactions, bundle.courses, bundle.kg_edges, splits)
        elapsed = perf_counter() - start
        stats = getattr(model, "stats", None)
        fit_stats[label] = {
            "Model": label,
            "TrainTimeSec": elapsed,
            "Params": int(getattr(stats, "n_params", 0) or 0),
            "LastLoss": float(getattr(stats, "last_loss", 0.0) or 0.0),
        }
        return model

    pop = timed("PopRec", PopularityScorer())
    itemknn = timed("ItemKNN", ItemKNNScorer())
    mc = timed("MC", MarkovChainScorer())
    srgnn = timed("SR-GNN", SessionGraphScorer())
    kg = timed("LightGCN-KG", GraphKGLiteScorer())
    gru = timed(
        "GRU4Rec",
        TorchSequenceScorer(
            "gru",
            hidden_dim=config.hidden_dim,
            max_len=config.max_seq_len,
            epochs=config.gru_epochs,
            seed=config.seed,
            dropout=config.dropout,
        ),
    )
    sas = timed(
        "SASRec",
        TorchSequenceScorer(
            "sasrec",
            hidden_dim=config.hidden_dim,
            max_len=config.max_seq_len,
            epochs=config.sasrec_epochs,
            seed=config.seed,
            dropout=config.dropout,
        ),
    )
    kg_sasrec = FusionWrapper(sas, kg, course_concept_map(bundle.courses), config.kg_alpha, True, "KG-SASRec")
    fit_stats["KG-SASRec"] = {
        "Model": "KG-SASRec",
        "TrainTimeSec": fit_stats["SASRec"]["TrainTimeSec"] + fit_stats["LightGCN-KG"]["TrainTimeSec"],
        "Params": fit_stats["SASRec"]["Params"],
        "LastLoss": fit_stats["SASRec"]["LastLoss"],
    }

    return {
        "PopRec": pop,
        "ItemKNN": itemknn,
        "MC": mc,
        "GRU4Rec": gru,
        "SASRec": sas,
        "SR-GNN": srgnn,
        "LightGCN-KG": kg,
        "KG-SASRec": kg_sasrec,
    }, fit_stats


def build_dataset_stats(bundle: DatasetBundle, splits: Dict[str, dict]) -> pd.DataFrame:
    interactions = bundle.interactions
    n_users = interactions["user_id"].nunique()
    n_courses = bundle.courses["course_id"].nunique()
    lengths = sequence_lengths(interactions)
    rows = [
        ("Source", bundle.source_name),
        ("Users", n_users),
        ("Courses", n_courses),
        ("Interactions", len(interactions)),
        ("Evaluable users", len(splits)),
        ("Knowledge graph edges", len(bundle.kg_edges)),
        ("Mean sequence length", round(float(lengths.mean()), 4)),
        ("Median sequence length", round(float(lengths.median()), 4)),
        ("Sparsity", round(float(sparsity(interactions, n_users, n_courses)), 6)),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def build_kg_stats(bundle: DatasetBundle) -> pd.DataFrame:
    edges = bundle.kg_edges
    node_rows = []
    for node_type in ["course", "concept", "teacher", "category"]:
        src = edges.loc[edges["src_type"] == node_type, "src_id"]
        dst = edges.loc[edges["dst_type"] == node_type, "dst_id"]
        node_rows.append({"Type": f"{node_type}_nodes", "Count": int(pd.concat([src, dst]).nunique())})
    rel_rows = [
        {"Type": f"edge_{rel}", "Count": int(count)}
        for rel, count in edges["relation"].value_counts().sort_index().items()
    ]
    return pd.DataFrame(node_rows + rel_rows)


def build_ablation(bundle, splits, all_items, sas, kg, concepts, config):
    variants = {
        "KG-SASRec": FusionWrapper(sas, kg, concepts, config.kg_alpha, True, "KG-SASRec"),
        "w/o KG": sas,
        "w/o StageGate": FusionWrapper(sas, kg, concepts, config.kg_alpha, False, "w/o StageGate"),
        "w/o FusionGate": FusionWrapper(sas, kg, concepts, 0.50, False, "w/o FusionGate"),
        "Only-KG": kg,
        "Only-Seq": sas,
    }
    relation_filters = {
        "w/o Prerequisite": ["prerequisite_of"],
        "w/o Concept": ["has_concept", "concept_cooccur"],
        "w/o Teacher/Category": ["taught_by", "has_category", "same_teacher", "same_category"],
    }
    for label, rels in relation_filters.items():
        filtered_edges = bundle.kg_edges[~bundle.kg_edges["relation"].isin(rels)]
        filtered_kg = GraphKGLiteScorer().fit(bundle.interactions, bundle.courses, filtered_edges, splits)
        variants[label] = FusionWrapper(sas, filtered_kg, concepts, config.kg_alpha, True, label)

    rows = []
    evals = {}
    full_ndcg = None
    for label, model in variants.items():
        eval_df = evaluate_model(model, splits, all_items, config.top_k)
        evals[label] = eval_df
        row = summarize_model_metrics(label, eval_df, config.top_k)
        if label == "KG-SASRec":
            full_ndcg = row["NDCG@10"]
        row["Variant"] = row.pop("Model")
        rows.append(row)
    table = pd.DataFrame(rows)
    if full_ndcg is None or full_ndcg == 0:
        table["RelativeDrop"] = 0.0
    else:
        table["RelativeDrop"] = (full_ndcg - table["NDCG@10"]) / full_ndcg
    return table, evals


def build_tail_analysis(evals: Dict[str, pd.DataFrame], splits: Dict[str, dict], interactions: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    train_counts: Dict[str, int] = {}
    for split in splits.values():
        for item in split["train"]:
            train_counts[item] = train_counts.get(item, 0) + 1
    count_series = pd.Series(train_counts, dtype=float)
    q20 = count_series.quantile(0.20) if not count_series.empty else 0
    q60 = count_series.quantile(0.60) if not count_series.empty else 0

    def group(item: str) -> str:
        value = train_counts.get(item, 0)
        if value <= q20:
            return "Tail"
        if value <= q60:
            return "Middle"
        return "Head"

    rows = []
    for model_name in ["PopRec", "SASRec", "LightGCN-KG", "KG-SASRec"]:
        df = evals[model_name].copy()
        df["Group"] = df["target"].map(group)
        for group_name, part in df.groupby("Group"):
            rows.append(
                {
                    "Model": model_name,
                    "Group": group_name,
                    "Recall@10": float(part["Recall@10"].mean()),
                    "NDCG@10": float(part["NDCG@10"].mean()),
                    "Users": int(len(part)),
                }
            )
    return pd.DataFrame(rows)


def build_history_length_analysis(evals: Dict[str, pd.DataFrame], splits: Dict[str, dict], config: ExperimentConfig) -> pd.DataFrame:
    length_group = {}
    for user_id, split in splits.items():
        length = len(split["train"])
        if length <= 10:
            label = "Short"
        elif length <= 30:
            label = "Medium"
        else:
            label = "Long"
        length_group[user_id] = label
    rows = []
    for model_name in ["PopRec", "SASRec", "LightGCN-KG", "KG-SASRec"]:
        df = evals[model_name].copy()
        df["Group"] = df["user_id"].map(length_group)
        for group_name, part in df.groupby("Group"):
            rows.append(
                {
                    "Model": model_name,
                    "Group": group_name,
                    "Recall@10": float(part["Recall@10"].mean()),
                    "NDCG@10": float(part["NDCG@10"].mean()),
                    "Users": int(len(part)),
                }
            )
    return pd.DataFrame(rows)


def build_stage_analysis(evals, splits, concepts, config, kg_model):
    stage_score = {}
    gate_rows = []
    for user_id, split in splits.items():
        history_concepts = set()
        for item in split["train"]:
            history_concepts |= concepts.get(item, set())
        target_concepts = concepts.get(split["test"], set())
        score = len(history_concepts & target_concepts) / max(len(history_concepts | target_concepts), 1)
        stage_score[user_id] = score
        gate_rows.append({"user_id": user_id, "gate_value": float(kg_model.stage_gate_value(split["train"])), "jaccard_to_target": score})
    scores = pd.Series(stage_score)
    low = scores.quantile(0.33)
    high = scores.quantile(0.66)

    def group(user_id: str) -> str:
        score = stage_score[user_id]
        if score <= low:
            return "Explore"
        if score >= high:
            return "Deepen"
        return "Mixed"

    rows = []
    for model_name in ["GRU4Rec", "SASRec", "KG-SASRec"]:
        df = evals[model_name].copy()
        df["Group"] = df["user_id"].map(group)
        for group_name, part in df.groupby("Group"):
            rows.append(
                {
                    "Model": model_name,
                    "Group": group_name,
                    "NDCG@10": float(part["NDCG@10"].mean()),
                    "Recall@10": float(part["Recall@10"].mean()),
                    "Users": int(len(part)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(gate_rows)


def build_sensitivity(bundle, splits, all_items, sas, kg, concepts, config):
    rows = []
    for alpha in [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]:
        model = FusionWrapper(sas, kg, concepts, alpha, False, f"KG alpha {alpha}")
        eval_df = evaluate_model(model, splits, all_items, config.top_k)
        summary = summarize_model_metrics("KG-SASRec", eval_df, config.top_k)
        rows.append(
            {
                "Parameter": "kg_alpha",
                "Value": alpha,
                "Recall@10": summary["Recall@10"],
                "NDCG@10": summary["NDCG@10"],
                "Observation": "Higher values rely more on knowledge graph signals.",
            }
        )
    for gate in [False, True]:
        model = FusionWrapper(sas, kg, concepts, config.kg_alpha, gate, f"stage_gate_{gate}")
        eval_df = evaluate_model(model, splits, all_items, config.top_k)
        summary = summarize_model_metrics("KG-SASRec", eval_df, config.top_k)
        rows.append(
            {
                "Parameter": "stage_gate",
                "Value": str(gate),
                "Recall@10": summary["Recall@10"],
                "NDCG@10": summary["NDCG@10"],
                "Observation": "Dynamic gate distinguishes exploration and deepening histories.",
            }
        )
    return pd.DataFrame(rows)


def build_efficiency(main_table: pd.DataFrame, fit_stats: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    metric_lookup = main_table.set_index("Model").to_dict("index")
    for label, stats in fit_stats.items():
        metric = metric_lookup.get(label, {})
        rows.append(
            {
                "Model": label,
                "Params": int(stats.get("Params", 0)),
                "TrainTimeSec": round(float(stats.get("TrainTimeSec", 0.0)), 4),
                "LastLoss": round(float(stats.get("LastLoss", 0.0)), 6),
                "Recall@10": float(metric.get("Recall@10", 0.0)),
                "NDCG@10": float(metric.get("NDCG@10", 0.0)),
                "CourseResourceFeasible": "Yes",
            }
        )
    return pd.DataFrame(rows)


def build_interpretability_cases(courses: pd.DataFrame, concepts: Dict[str, set[str]], eval_df: pd.DataFrame, splits: Dict[str, dict]) -> pd.DataFrame:
    course_name = dict(zip(courses["course_id"].astype(str), courses["course_name"].astype(str)))
    rows = []
    candidates = eval_df.sort_values("rank").head(5)
    for row in candidates.itertuples(index=False):
        split = splits[row.user_id]
        history = split["train"][-6:]
        rec = str(row.target)
        rec_concepts = concepts.get(rec, set())
        shared = []
        for item in history:
            shared.extend(sorted(concepts.get(item, set()) & rec_concepts))
        shared = list(dict.fromkeys(shared))[:8]
        rows.append(
            {
                "UserId": row.user_id,
                "HistoryCourseIds": ";".join(history),
                "HistoryCourses": " -> ".join(course_name.get(item, item) for item in history),
                "RecommendedCourseId": rec,
                "RecommendedCourse": course_name.get(rec, rec),
                "Rank": int(row.rank),
                "SharedConcepts": ";".join(shared),
                "Explanation": "Recommended because recent courses and the target course share concepts or graph neighbors."
                if shared
                else "Recommended mainly through sequence transition and course graph proximity.",
            }
        )
    return pd.DataFrame(rows)


def _deduplicate_interactions(bundle: DatasetBundle) -> DatasetBundle:
    interactions = bundle.interactions.drop_duplicates(["user_id", "course_id", "timestamp"]).copy()
    return DatasetBundle(interactions, bundle.courses, bundle.kg_edges, bundle.source_name)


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


def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
