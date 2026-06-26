# Data Directory

本目录只保存数据说明。正式数据文件不推送。

推荐结构：

```text
data/
├── raw/            # 官方原始数据，git ignored
└── processed/      # 整理后的 CSV，git ignored
```

官方来源：

- MOOCCube: https://github.com/thukg/MOOCCube
- MOOCCubeX: https://github.com/THU-KEG/MOOCCubeX

最小可运行 CSV：

- `interactions.csv`: `user_id,course_id,timestamp,watch_time`
- `courses.csv`: `course_id,course_name,category,teacher,level,concepts,prerequisites`
- `kg_edges.csv`: 可选；不存在时由 `courses.csv` 自动构建。

