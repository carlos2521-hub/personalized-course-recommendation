from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import matplotlib.pyplot as plt
from matplotlib import font_manager
import networkx as nx
import numpy as np
import pandas as pd

from .data import course_concept_map, sequence_lengths


def configure_plot_fonts() -> None:
    for font_path in [
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData/PingFang.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ]:
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = ["Arial Unicode MS", "STHeiti", "DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "STHeiti", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save_all_figures(
    output_dir: Path,
    interactions: pd.DataFrame,
    courses: pd.DataFrame,
    kg_edges: pd.DataFrame,
    main_table: pd.DataFrame,
    ablation_table: pd.DataFrame,
    tail_table: pd.DataFrame,
    sensitivity_table: pd.DataFrame,
    efficiency_table: pd.DataFrame,
    stage_gate_values: pd.DataFrame,
    case_table: pd.DataFrame,
) -> None:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    configure_plot_fonts()

    _sequence_length_distribution(fig_dir, interactions)
    _course_long_tail(fig_dir, interactions)
    _category_distribution(fig_dir, courses)
    _kg_schema(fig_dir)
    _model_comparison(fig_dir, main_table)
    _ablation(fig_dir, ablation_table)
    _tail(fig_dir, tail_table)
    _kg_weight_sensitivity(fig_dir, sensitivity_table)
    _stage_gate_distribution(fig_dir, stage_gate_values)
    _efficiency(fig_dir, efficiency_table)
    _attention_heatmap(fig_dir, courses, case_table)
    _kg_path_case(fig_dir, courses, kg_edges, case_table)


def _sequence_length_distribution(fig_dir: Path, interactions: pd.DataFrame) -> None:
    lengths = sequence_lengths(interactions)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.hist(lengths, bins=18, color="#357ABD", edgecolor="white")
    ax.set_title("User Learning Sequence Length Distribution")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Users")
    fig.tight_layout()
    fig.savefig(fig_dir / "user_sequence_lengths.png", dpi=180)
    plt.close(fig)


def _course_long_tail(fig_dir: Path, interactions: pd.DataFrame) -> None:
    counts = interactions["course_id"].value_counts().sort_values(ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(np.arange(1, len(counts) + 1), counts.values, color="#C84C31", linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Course Interaction Long-Tail Distribution")
    ax.set_xlabel("Course rank (log)")
    ax.set_ylabel("Interactions (log)")
    fig.tight_layout()
    fig.savefig(fig_dir / "course_long_tail.png", dpi=180)
    plt.close(fig)


def _category_distribution(fig_dir: Path, courses: pd.DataFrame) -> None:
    counts = courses["category"].value_counts()
    if len(counts) > 20:
        top = counts.head(20)
        counts = pd.concat([top, pd.Series({"Other": counts.iloc[20:].sum()})])
    counts = counts.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.barh(counts.index, counts.values, color="#4F9D69")
    ax.set_title("Course Count by Category")
    ax.set_xlabel("Courses")
    fig.tight_layout()
    fig.savefig(fig_dir / "category_distribution.png", dpi=180)
    plt.close(fig)


def _kg_schema(fig_dir: Path) -> None:
    graph = nx.DiGraph()
    edges = [
        ("Course", "Concept", "has concept"),
        ("Course", "Teacher", "taught by"),
        ("Course", "Category", "has category"),
        ("Course", "Course", "prerequisite / cooccur"),
        ("Concept", "Course", "shared by"),
    ]
    for src, dst, label in edges:
        graph.add_edge(src, dst, label=label)
    pos = {
        "Course": (0, 0),
        "Concept": (1.6, 0.9),
        "Teacher": (1.6, 0.0),
        "Category": (1.6, -0.9),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    nx.draw_networkx_nodes(graph, pos, node_size=2400, node_color=["#357ABD", "#6AA84F", "#E69138", "#8E7CC3"], ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=10, font_color="white", ax=ax)
    nx.draw_networkx_edges(graph, pos, arrowstyle="-|>", arrowsize=18, width=1.6, edge_color="#555555", ax=ax)
    labels = nx.get_edge_attributes(graph, "label")
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=labels, font_size=8, ax=ax)
    ax.set_title("Course Knowledge Graph Schema")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "kg_schema.png", dpi=180)
    plt.close(fig)


def _model_comparison(fig_dir: Path, table: pd.DataFrame) -> None:
    plot = table.set_index("Model")[["Recall@10", "NDCG@10"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    plot.plot(kind="bar", ax=ax, color=["#357ABD", "#C84C31"])
    ax.set_title("Main Model Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(0.05, float(plot.max().max()) * 1.25))
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def _ablation(fig_dir: Path, table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(table["Variant"], table["NDCG@10"], color="#8E7CC3")
    ax.set_title("Ablation Study on NDCG@10")
    ax.set_ylabel("NDCG@10")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_ndcg.png", dpi=180)
    plt.close(fig)


def _tail(fig_dir: Path, table: pd.DataFrame) -> None:
    pivot = table.pivot(index="Model", columns="Group", values="Recall@10").fillna(0.0)
    pivot = pivot.reindex(columns=["Head", "Middle", "Tail"], fill_value=0.0)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    pivot.plot(kind="bar", ax=ax, color=["#357ABD", "#E69138", "#6AA84F"])
    ax.set_title("Head/Middle/Tail Course Recall@10")
    ax.set_ylabel("Recall@10")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(fig_dir / "tail_recall.png", dpi=180)
    plt.close(fig)


def _kg_weight_sensitivity(fig_dir: Path, table: pd.DataFrame) -> None:
    subset = table[table["Parameter"] == "kg_alpha"].copy()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(subset["Value"].astype(float), subset["NDCG@10"], marker="o", color="#357ABD")
    ax.set_title("KG Weight Sensitivity")
    ax.set_xlabel("KG weight alpha")
    ax.set_ylabel("NDCG@10")
    fig.tight_layout()
    fig.savefig(fig_dir / "kg_weight_sensitivity.png", dpi=180)
    plt.close(fig)


def _stage_gate_distribution(fig_dir: Path, table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.hist(table["gate_value"], bins=18, color="#4F9D69", edgecolor="white")
    ax.set_title("Learning Stage Gate Value Distribution")
    ax.set_xlabel("Dynamic KG fusion weight")
    ax.set_ylabel("Users")
    fig.tight_layout()
    fig.savefig(fig_dir / "stage_gate_distribution.png", dpi=180)
    plt.close(fig)


def _efficiency(fig_dir: Path, table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    sizes = np.maximum(table["Params"].astype(float) / max(table["Params"].max(), 1), 0.05) * 420
    ax.scatter(table["TrainTimeSec"], table["NDCG@10"], s=sizes, color="#C84C31", alpha=0.75)
    for _, row in table.iterrows():
        ax.annotate(
            row["Model"],
            (row["TrainTimeSec"], row["NDCG@10"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_title("Effectiveness vs Training Time")
    ax.set_xlabel("Training time (seconds)")
    ax.set_ylabel("NDCG@10")
    fig.tight_layout()
    fig.savefig(fig_dir / "efficiency_tradeoff.png", dpi=180)
    plt.close(fig)


def _attention_heatmap(fig_dir: Path, courses: pd.DataFrame, case_table: pd.DataFrame) -> None:
    if case_table.empty:
        return
    row = case_table.iloc[0]
    history = str(row["HistoryCourseIds"]).split(";")
    rec = str(row["RecommendedCourseId"])
    concepts = course_concept_map(courses)
    rec_concepts = concepts.get(rec, set())
    weights = []
    labels = []
    for cid in history[-8:]:
        overlap = len(concepts.get(cid, set()) & rec_concepts)
        union = len(concepts.get(cid, set()) | rec_concepts) or 1
        weights.append(overlap / union)
        labels.append(cid)
    if not weights:
        return
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    data = np.array([weights])
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=0, vmax=max(weights) or 1)
    ax.set_yticks([0])
    ax.set_yticklabels(["Attention"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35)
    ax.set_title("Case Attention Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "attention_heatmap_case.png", dpi=180)
    plt.close(fig)


def _kg_path_case(fig_dir: Path, courses: pd.DataFrame, kg_edges: pd.DataFrame, case_table: pd.DataFrame) -> None:
    if case_table.empty:
        return
    row = case_table.iloc[0]
    history = str(row["HistoryCourseIds"]).split(";")[-3:]
    rec = str(row["RecommendedCourseId"])
    concepts = course_concept_map(courses)
    rec_concepts = concepts.get(rec, set())
    graph = nx.Graph()
    graph.add_node(rec, kind="course")
    for cid in history:
        graph.add_node(cid, kind="course")
        shared = list(concepts.get(cid, set()) & rec_concepts)[:2]
        for concept in shared:
            graph.add_node(concept, kind="concept")
            graph.add_edge(cid, concept)
            graph.add_edge(concept, rec)
    if graph.number_of_edges() == 0:
        return
    colors = ["#357ABD" if graph.nodes[n]["kind"] == "course" else "#6AA84F" for n in graph.nodes]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    pos = nx.spring_layout(graph, seed=7)
    nx.draw_networkx(graph, pos, node_color=colors, node_size=1300, font_size=8, edge_color="#777777", ax=ax)
    ax.set_title("Knowledge Graph Path for Recommendation Case")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "kg_path_case.png", dpi=180)
    plt.close(fig)
