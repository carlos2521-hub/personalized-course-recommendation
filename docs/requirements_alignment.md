# 课程提交要求对齐清单

| 课程要求 | 当前仓库对应内容 | 状态 |
| --- | --- | --- |
| 问题驱动类论文结构 | `docs/project_report_draft.md` | 已准备，待填完整实验结果 |
| 数据来源注明 | `README.md`, `data/README.md` | 已准备 |
| Notebook 导出文件，含输出结果 | `scripts/create_results_notebook.py`, `notebooks/01_reproducible_results.ipynb` | 脚本已准备，待完整数据运行后执行 |
| 基准模型比较 | `scripts/run_experiments.py`, `results/tables/main_comparison.csv` | 代码已准备，待运行 |
| 消融实验 | `results/tables/ablation.csv` | 代码已准备，待运行 |
| 敏感性分析 | `results/tables/sensitivity.csv` | 代码已准备，待运行 |
| 可解释性分析 | `results/tables/interpretability_cases.csv`, `results/figures/*case*.png` | 代码已准备，待运行 |
| 结果可复现，不篡改 | 固定 seed、自动生成 CSV、Notebook 读取 CSV | 已落实 |
| 小组贡献表 | `docs/contribution_and_challenge_records.md` | 已准备 |
| 个人项目攻坚记录 | `docs/contribution_and_challenge_records.md` | 已准备 |
| 数据集不推送 | `.gitignore` 忽略 `data/raw/`, `data/processed/` | 已落实 |
| 结果需要推送 | `.gitignore` 保留 `results/tables/`, `results/figures/` | 已落实 |

