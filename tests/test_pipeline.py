from __future__ import annotations

from pathlib import Path

import pandas as pd

from course_recommender.experiment import ExperimentConfig, run_full_experiment


def test_pipeline_with_prepared_csv(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    courses = pd.DataFrame(
        [
            {
                "course_id": f"C{i}",
                "course_name": f"Course {i}",
                "category": "AI" if i <= 4 else "Business",
                "teacher": f"T{i % 2}",
                "level": 1,
                "concepts": "Python;ML" if i <= 4 else "Marketing;CRM",
                "prerequisites": "",
                "description": "",
            }
            for i in range(1, 9)
        ]
    )
    interactions = []
    sequences = {
        "U1": ["C1", "C2", "C3", "C4", "C5"],
        "U2": ["C1", "C3", "C4", "C2", "C6"],
        "U3": ["C5", "C6", "C7", "C8", "C1"],
        "U4": ["C2", "C3", "C1", "C4", "C8"],
        "U5": ["C6", "C5", "C7", "C8", "C2"],
        "U6": ["C3", "C4", "C1", "C2", "C5"],
    }
    for user, seq in sequences.items():
        for idx, course in enumerate(seq):
            interactions.append({"user_id": user, "course_id": course, "timestamp": idx, "watch_time": 1})
    pd.DataFrame(interactions).to_csv(data_dir / "interactions.csv", index=False)
    courses.to_csv(data_dir / "courses.csv", index=False)

    output_dir = tmp_path / "results"
    tables = run_full_experiment(
        output_dir=output_dir,
        config=ExperimentConfig(hidden_dim=16, max_seq_len=8, gru_epochs=1, sasrec_epochs=1),
        data_dir=data_dir,
    )

    assert "main_comparison" in tables
    assert (output_dir / "tables/main_comparison.csv").exists()
    assert (output_dir / "figures/model_comparison.png").exists()
    assert tables["dataset_stats"].loc[tables["dataset_stats"]["Metric"] == "Users", "Value"].iloc[0] == 6

