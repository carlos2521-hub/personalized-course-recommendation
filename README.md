# Personalized Course Recommendation with Learning-Stage KG-SASRec

本仓库对应《智能商务》问题驱动类课程项目：

**面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱**

项目围绕在线课程/知识付费平台的下一门课程推荐任务，提供从数据预处理、课程知识图谱构建、基线模型、轻量 KG-SASRec、实验评估到图表输出的可复现实验骨架。

## 当前交付状态

- 已实现：完整 MOOCCube 数据加载、leave-one-out 划分、PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN-lite、LightGCN-KG、KG-SASRec、消融/分组/敏感性/可解释性/效率结果导出。
- 已准备：`scripts/run_experiments.py` 正式实验入口、`scripts/create_results_notebook.py` Notebook 生成入口、论文/PPT/贡献记录草稿。
- 待运行：完整数据下载完成后，执行正式实验并把 `results/` 与 Notebook 输出推送。
- 未入库：真实 MOOCCube 数据集、训练 checkpoint、大型中间数据。

> 重要说明：正式论文数值必须由完整 MOOCCube 数据运行生成。仓库不会提交样例数据或削减版结果。

## 数据来源

正式实验建议使用清华大学知识工程实验室公开数据：

- MOOCCube: <https://github.com/thukg/MOOCCube>
- MOOCCubeX: <https://github.com/THU-KEG/MOOCCubeX>

将下载后的数据放在 `data/raw/` 或整理后的 `data/processed/`。这些目录已被 `.gitignore` 排除，不会推送到 GitHub。

若使用自整理 CSV，推荐字段如下。若直接使用官方 MOOCCube zip 或解压目录，可以跳过手工整理，见“快速运行”。

`data/processed/interactions.csv`

| 字段 | 含义 |
| --- | --- |
| `user_id` | 用户 ID |
| `course_id` | 课程 ID |
| `timestamp` | 学习/选课时间戳 |
| `watch_time` | 可选，学习时长 |

`data/processed/courses.csv`

| 字段 | 含义 |
| --- | --- |
| `course_id` | 课程 ID |
| `course_name` | 课程名 |
| `category` | 课程类别 |
| `teacher` | 教师/讲师 |
| `level` | 难度或阶段 |
| `concepts` | 知识点列表，使用 `;` 分隔 |
| `prerequisites` | 先修课程列表，使用 `;` 分隔 |

`data/processed/kg_edges.csv` 可选，若不存在会由课程元数据自动构建。

## 快速运行

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/run_experiments.py --mooccube-raw /path/to/mooccube_parent_dir
python scripts/create_results_notebook.py --data-root /path/to/mooccube_parent_dir
```

其中 `/path/to/mooccube_parent_dir` 可以是：

- 含 `MOOCCube.zip` 的目录；
- 含解压后 `MOOCCube/entities/course.json` 的父目录；
- 直接含 `entities/course.json` 的 MOOCCube 根目录。

如果已经准备好统一 CSV：

```bash
python scripts/run_experiments.py --data-dir data/processed
python scripts/create_results_notebook.py --data-dir data/processed
```

## 结果位置

| 内容 | 路径 |
| --- | --- |
| 数据统计表 | `results/tables/dataset_stats.csv` |
| 图谱统计表 | `results/tables/kg_stats.csv` |
| 主模型对比 | `results/tables/main_comparison.csv` |
| 消融实验 | `results/tables/ablation.csv` |
| 长尾课程实验 | `results/tables/tail_analysis.csv` |
| 用户历史长度实验 | `results/tables/history_length_analysis.csv` |
| 学习阶段实验 | `results/tables/stage_analysis.csv` |
| 超参数敏感性 | `results/tables/sensitivity.csv` |
| 效率与资源消耗 | `results/tables/efficiency.csv` |
| 可解释性案例 | `results/tables/interpretability_cases.csv` |
| Notebook 输出 | `notebooks/01_reproducible_results.ipynb` |

## 论文实验映射

| 课程要求 | 仓库对应文件 |
| --- | --- |
| 数据介绍、字段描述 | `README.md`, `data/README.md`, `results/tables/dataset_stats.csv` |
| 基准模型比较 | `results/tables/main_comparison.csv` |
| 消融实验 | `results/tables/ablation.csv` |
| 长尾课程分析 | `results/tables/tail_analysis.csv` |
| 用户阶段/历史长度分析 | `results/tables/stage_analysis.csv`, `results/tables/history_length_analysis.csv` |
| 敏感性分析 | `results/tables/sensitivity.csv` |
| 可解释性分析 | `results/tables/interpretability_cases.csv`, `results/figures/*case*.png` |
| Notebook 导出且含输出 | `notebooks/01_reproducible_results.ipynb` |
| 贡献表与攻坚记录 | `docs/contribution_and_challenge_records.md` |

## 项目结构

```text
.
├── configs/                    # 实验配置
├── data/                       # 数据说明；raw/processed 不入库
├── docs/                       # 论文草稿、PPT大纲、课程要求对齐
├── notebooks/                  # Notebook 导出文件
├── results/                    # 可推送的结果 CSV 和图表
├── scripts/                    # 运行入口
├── src/course_recommender/     # 推荐实验代码
└── tests/                      # 轻量测试
```

## 可复现性约定

- 默认随机种子：`2026`。
- 默认划分：每个用户倒数第一门课程为 test，倒数第二门课程为 validation，其余为 train。
- 默认评估：全候选课程排序，训练历史课程不参与推荐。
- 深度序列模型默认对每个可评估用户构造一个 next-item 训练样本，避免在课程项目本地环境中把所有前缀展开到过重的训练规模；完整用户和课程候选不抽样。
- 不做用户抽样，不做课程抽样。只有历史课程少于 3 门的用户无法构造 train/valid/test，因此不进入下一门课程预测评估。
- 正式论文表格必须直接来自 `results/tables/*.csv` 或 Notebook 输出，不手工改数值。
