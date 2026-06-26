#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the course-project result notebook.")
    parser.add_argument("--output", type=Path, default=Path("notebooks/01_reproducible_results.ipynb"))
    parser.add_argument("--data-root", type=str, default="data/raw")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--results-dir", type=str, default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_arg = f"--data-dir {args.data_dir}" if args.data_dir else f"--mooccube-raw {args.data_root}"
    notebook = {
        "cells": [
            markdown_cell(
                """
# MOOCCube 个性化课程推荐实验复现 Notebook

本 Notebook 对应《智能商务》问题驱动类课程项目：

**面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱**

运行约定：

- 使用完整 MOOCCube 数据，不提交数据集到仓库；
- 由代码自动生成 `results/tables/*.csv` 和 `results/figures/*.png`；
- 论文表格和图必须与本 Notebook 输出一致。
"""
            ),
            code_cell(
                f"""
from pathlib import Path
import pandas as pd
import sys

ROOT = Path.cwd()
if not (ROOT / "results").exists() and (ROOT.parent / "results").exists():
    ROOT = ROOT.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

RESULTS_DIR = ROOT / "{args.results_dir}"
DATA_ROOT = ROOT / "{args.data_root}"
DATA_DIR = ROOT / "{args.data_dir}" if "{args.data_dir}" else None
"""
            ),
            markdown_cell(
                """
## 1. 运行完整实验

如果 `results/tables/main_comparison.csv` 已存在，可以跳过本单元，直接查看结果表和图。
"""
            ),
            code_cell(
                f"""
# 正式运行命令，取消注释即可执行。
# !python scripts/run_experiments.py {data_arg} --output-dir {args.results_dir}
"""
            ),
            markdown_cell("## 2. 数据集与知识图谱统计"),
            code_cell(
                """
dataset_stats = pd.read_csv(RESULTS_DIR / "tables/dataset_stats.csv")
kg_stats = pd.read_csv(RESULTS_DIR / "tables/kg_stats.csv")
display(dataset_stats)
display(kg_stats)
"""
            ),
            markdown_cell("## 3. 主模型对比"),
            code_cell(
                """
main = pd.read_csv(RESULTS_DIR / "tables/main_comparison.csv")
display(main)
"""
            ),
            markdown_cell("## 4. 消融实验"),
            code_cell(
                """
ablation = pd.read_csv(RESULTS_DIR / "tables/ablation.csv")
display(ablation)
"""
            ),
            markdown_cell("## 5. 长尾课程、历史长度与学习阶段分组"),
            code_cell(
                """
for name in ["tail_analysis", "history_length_analysis", "stage_analysis"]:
    print(f"\\n{name}")
    display(pd.read_csv(RESULTS_DIR / f"tables/{name}.csv"))
"""
            ),
            markdown_cell("## 6. 敏感性分析与效率分析"),
            code_cell(
                """
sensitivity = pd.read_csv(RESULTS_DIR / "tables/sensitivity.csv")
efficiency = pd.read_csv(RESULTS_DIR / "tables/efficiency.csv")
display(sensitivity)
display(efficiency)
"""
            ),
            markdown_cell("## 7. 可解释性案例"),
            code_cell(
                """
cases = pd.read_csv(RESULTS_DIR / "tables/interpretability_cases.csv")
display(cases)
"""
            ),
            markdown_cell("## 8. 论文图表预览"),
            code_cell(
                """
from IPython.display import Image, display

for fig in sorted((RESULTS_DIR / "figures").glob("*.png")):
    print(fig.name)
    display(Image(filename=str(fig)))
"""
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
