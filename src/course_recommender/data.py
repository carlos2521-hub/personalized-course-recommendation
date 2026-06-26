from __future__ import annotations

import ast
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    interactions: pd.DataFrame
    courses: pd.DataFrame
    kg_edges: pd.DataFrame
    source_name: str


def _split_semicolon(value: object) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def generate_demo_dataset(
    seed: int = 2026,
    n_users: int = 180,
    n_courses: int = 96,
) -> DatasetBundle:
    """Create a deterministic MOOC-like smoke-test dataset.

    The generated data is intentionally small and clearly marked as demo data.
    It exercises sequence, graph, long-tail, and stage-gate code paths without
    pretending to be the formal MOOCCube result.
    """

    rng = np.random.default_rng(seed)
    categories = ["Programming", "Data Science", "Business", "Design", "Mathematics", "AI"]
    concept_bank = {
        "Programming": ["Python", "OOP", "API", "Debugging", "Web", "Data Structure"],
        "Data Science": ["SQL", "Visualization", "Statistics", "ETL", "Experiment", "Dashboard"],
        "Business": ["Marketing", "Strategy", "Finance", "Operations", "CRM", "Growth"],
        "Design": ["Typography", "UX", "Color", "Prototype", "Portfolio", "Brand"],
        "Mathematics": ["Linear Algebra", "Calculus", "Probability", "Optimization", "Matrix", "Proof"],
        "AI": ["Machine Learning", "Deep Learning", "NLP", "Recommendation", "Graph", "Transformer"],
    }

    courses: List[dict] = []
    for idx in range(n_courses):
        category = categories[idx % len(categories)]
        level = 1 + (idx // len(categories)) % 5
        teacher = f"T{(idx % 14) + 1:02d}"
        category_concepts = concept_bank[category]
        n_concepts = int(rng.integers(2, 5))
        concepts = sorted(rng.choice(category_concepts, size=n_concepts, replace=False).tolist())
        if rng.random() < 0.35:
            other_category = categories[int(rng.integers(0, len(categories)))]
            concepts.append(rng.choice(concept_bank[other_category]))
        course_id = f"C{idx + 1:04d}"
        prereq = ""
        if level > 1:
            prior_candidates = [
                f"C{j + 1:04d}"
                for j in range(idx)
                if categories[j % len(categories)] == category and 1 + (j // len(categories)) % 5 == level - 1
            ]
            if prior_candidates:
                prereq = rng.choice(prior_candidates)
        courses.append(
            {
                "course_id": course_id,
                "course_name": f"{category} Level {level} Course {idx + 1}",
                "category": category,
                "teacher": teacher,
                "level": level,
                "concepts": ";".join(dict.fromkeys(concepts)),
                "prerequisites": prereq,
                "description": f"{category} course covering {', '.join(concepts[:3])}.",
            }
        )

    courses_df = pd.DataFrame(courses)
    by_category = {
        category: courses_df[courses_df["category"] == category]["course_id"].tolist()
        for category in categories
    }
    course_concepts = {
        row.course_id: set(_split_semicolon(row.concepts))
        for row in courses_df.itertuples(index=False)
    }

    interactions: List[dict] = []
    base_ts = 1_700_000_000
    for user_idx in range(n_users):
        user_id = f"U{user_idx + 1:04d}"
        primary = rng.choice(categories)
        secondary = rng.choice([c for c in categories if c != primary])
        seq_len = int(rng.integers(6, 28))
        seen: set[str] = set()
        learned_concepts: set[str] = set()
        last_course = None
        for step in range(seq_len):
            stage_roll = rng.random()
            if stage_roll < 0.18:
                target_category = secondary
            elif stage_roll < 0.30:
                target_category = rng.choice(categories)
            else:
                target_category = primary

            candidates = [c for c in by_category[target_category] if c not in seen]
            if not candidates:
                candidates = [c for c in courses_df["course_id"].tolist() if c not in seen]
            if not candidates:
                break

            desired_level = min(5, 1 + step // 5)
            scored = []
            for cid in candidates:
                course = courses_df.loc[courses_df.course_id == cid].iloc[0]
                overlap = len(course_concepts[cid] & learned_concepts)
                novelty = len(course_concepts[cid] - learned_concepts)
                level_bonus = -abs(int(course.level) - desired_level)
                prereq_bonus = 0.4 if course.prerequisites and course.prerequisites in seen else 0.0
                continuity_bonus = 0.25 if last_course and overlap else 0.0
                score = 0.5 * overlap + 0.25 * novelty + level_bonus + prereq_bonus + continuity_bonus
                score += float(rng.normal(0, 0.35))
                scored.append((score, cid))
            scored.sort(reverse=True)
            chosen = scored[0][1]
            seen.add(chosen)
            learned_concepts.update(course_concepts[chosen])
            last_course = chosen
            interactions.append(
                {
                    "user_id": user_id,
                    "course_id": chosen,
                    "timestamp": base_ts + user_idx * 10_000 + step * int(rng.integers(1_000, 8_000)),
                    "watch_time": int(rng.integers(10, 240)),
                }
            )

    interactions_df = pd.DataFrame(interactions).sort_values(["user_id", "timestamp"])
    kg_edges = build_kg_edges(courses_df)
    return DatasetBundle(interactions_df, courses_df, kg_edges, "demo_smoke_test")


def load_dataset(data_dir: Path) -> DatasetBundle:
    interactions_path = data_dir / "interactions.csv"
    courses_path = data_dir / "courses.csv"
    kg_path = data_dir / "kg_edges.csv"
    if not interactions_path.exists() or not courses_path.exists():
        raise FileNotFoundError(
            f"Expected {interactions_path} and {courses_path}. Use --demo for the built-in smoke test."
        )
    interactions = pd.read_csv(interactions_path)
    courses = pd.read_csv(courses_path)
    kg_edges = pd.read_csv(kg_path) if kg_path.exists() else build_kg_edges(courses)
    return DatasetBundle(interactions, courses, kg_edges, f"local:{data_dir}")


def ensure_mooccube_extracted(raw_dir: Path) -> Path:
    """Return the directory that contains the official MOOCCube files.

    The official GitHub repository only stores download links. The full data is
    distributed as MOOCCube.zip. This helper keeps data outside git while making
    the experiment entrypoint deterministic.
    """

    raw_dir = Path(raw_dir)
    zip_path_from_arg: Path | None = raw_dir if raw_dir.is_file() else None
    if zip_path_from_arg:
        search_roots = [zip_path_from_arg.parent, Path("data/raw")]
    else:
        search_roots = [raw_dir]

    for root in search_roots:
        found = _find_mooccube_root(root)
        if found:
            return found

    if zip_path_from_arg:
        zip_path = zip_path_from_arg
        extract_root = Path("data/raw")
    else:
        zip_path = raw_dir / "MOOCCube.zip"
        extract_root = raw_dir

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Could not find extracted MOOCCube files or {zip_path}. "
            "Download the official full zip from http://lfs.aminer.cn/misc/moocdata/data/MOOCCube.zip"
        )
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"{zip_path} is not a valid complete zip file. If it is a partial download, replace it with the full MOOCCube.zip.")

    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_root)

    found = _find_mooccube_root(extract_root)
    if found:
        return found
    raise FileNotFoundError(f"Extracted {zip_path}, but could not locate entities/course.json")


def _find_mooccube_root(raw_dir: Path) -> Path | None:
    raw_dir = Path(raw_dir)
    candidates = [
        raw_dir / "MOOCCube" / "entities",
        raw_dir / "MOOCCube" / "MOOCCube" / "entities",
        raw_dir / "entities",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.parent
    found = list(raw_dir.glob("**/entities/course.json"))
    if found:
        return found[0].parents[1]
    return None


def load_mooccube_full(raw_dir: Path, cache_dir: Path | None = None) -> DatasetBundle:
    """Load the official full MOOCCube data without sampling.

    It uses user course registration order for interactions and course metadata
    plus concept/video/teacher/school relations for the knowledge graph when
    those files are available.
    """

    root = ensure_mooccube_extracted(raw_dir)
    if cache_dir:
        cache_dir = Path(cache_dir)
        interactions_path = cache_dir / "interactions.csv"
        courses_path = cache_dir / "courses.csv"
        kg_path = cache_dir / "kg_edges.csv"
        meta_path = cache_dir / "source_meta.json"
        if interactions_path.exists() and courses_path.exists() and kg_path.exists():
            return DatasetBundle(
                pd.read_csv(interactions_path),
                pd.read_csv(courses_path),
                pd.read_csv(kg_path),
                f"official_mooccube_full:{root}",
            )

    courses_raw = _read_jsonl(root / "entities" / "course.json")
    users_raw = _read_jsonl(root / "entities" / "user.json")
    teachers = _read_optional_jsonl_map(root / "entities" / "teacher.json", "id", "name")
    schools = _read_optional_jsonl_map(root / "entities" / "school.json", "id", "name")

    course_teacher = _read_pair_relation(
        root,
        [
            "relations/course-teacher.txt",
            "relations/teacher-course.txt",
            "relations/course-teacher.json",
            "relations/teacher-course.json",
        ],
    )
    course_school = _read_pair_relation(
        root,
        [
            "relations/course-school.txt",
            "relations/school-course.txt",
            "relations/course-school.json",
            "relations/school-course.json",
        ],
    )
    course_concepts = _load_course_concepts(root, courses_raw)
    prereq_pairs: Dict[str, List[str]] = {}

    courses = _normalize_courses(courses_raw, course_concepts, course_teacher, course_school, teachers, schools, prereq_pairs)
    interactions = _normalize_user_interactions(users_raw)
    valid_courses = set(courses["course_id"].astype(str))
    interactions = interactions[interactions["course_id"].isin(valid_courses)].sort_values(["user_id", "timestamp"])
    kg_edges = pd.concat([build_kg_edges(courses), _load_concept_prerequisite_edges(root)], ignore_index=True).drop_duplicates()

    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        interactions.to_csv(cache_dir / "interactions.csv", index=False)
        courses.to_csv(cache_dir / "courses.csv", index=False)
        kg_edges.to_csv(cache_dir / "kg_edges.csv", index=False)
        (cache_dir / "source_meta.json").write_text(
            json.dumps(
                {
                    "source": "official_mooccube_full",
                    "root": str(root),
                    "users_raw": len(users_raw),
                    "courses_raw": len(courses_raw),
                    "interactions": len(interactions),
                    "courses": len(courses),
                    "kg_edges": len(kg_edges),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return DatasetBundle(interactions, courses, kg_edges, f"official_mooccube_full:{root}")


def _read_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _read_optional_jsonl_map(path: Path, key_field: str, value_field: str) -> Dict[str, str]:
    if not path.exists():
        return {}
    result: Dict[str, str] = {}
    for row in _read_jsonl(path):
        key = str(row.get(key_field, ""))
        if key:
            result[key] = str(row.get(value_field, key))
    return result


def _read_pair_relation(root: Path, candidates: List[str]) -> Dict[str, List[str]]:
    relation: Dict[str, List[str]] = {}
    for rel in candidates:
        path = root / rel
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                left, right = parts[0], parts[1]
                if rel.endswith("teacher-course.txt") or rel.endswith("school-course.txt") or rel.endswith("teacher-course.json") or rel.endswith("school-course.json"):
                    left, right = right, left
                relation.setdefault(left, []).append(right)
    return relation


def _load_course_concepts(root: Path, courses_raw: List[dict]) -> Dict[str, set[str]]:
    for concept_course in [
        root / "relations" / "concept-course.txt",
        root / "relations" / "course-concept.txt",
        root / "relations" / "concept-course.json",
        root / "relations" / "course-concept.json",
    ]:
        if not concept_course.exists():
            continue
        mapping: Dict[str, set[str]] = {}
        with concept_course.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                left, right = parts[0], parts[1]
                if left.startswith("C_") and right.startswith("K_"):
                    course_id, concept_id = left, right
                elif right.startswith("C_") and left.startswith("K_"):
                    course_id, concept_id = right, left
                else:
                    continue
                mapping.setdefault(course_id, set()).add(concept_id)
        if mapping:
            return mapping

    concept_video_paths = [
        root / "relations" / "concept-video.txt",
        root / "relations" / "video-concept.txt",
    ]
    video_to_course: Dict[str, str] = {}
    for row in courses_raw:
        course_id = str(row.get("id") or row.get("course_id") or row.get("core_id"))
        for video_id in _coerce_list(row.get("video_order")):
            video_to_course[str(video_id)] = course_id
        for resource in _coerce_list(row.get("resource")):
            if isinstance(resource, dict) and str(resource.get("resource_type")) == "video":
                video_to_course[str(resource.get("resource_id"))] = course_id

    mapping: Dict[str, set[str]] = {}
    for path in concept_video_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                left, right = parts[0], parts[1]
                if left.startswith("K_"):
                    concept_id, video_id = left, right
                else:
                    video_id, concept_id = left, right
                course_id = video_to_course.get(video_id)
                if course_id:
                    mapping.setdefault(course_id, set()).add(concept_id)
    return mapping


def _load_concept_prerequisite_edges(root: Path) -> pd.DataFrame:
    edges: List[dict] = []
    for path in [
        root / "relations" / "prerequisite-dependency.json",
        root / "relations" / "prerequisite-dependency.txt",
        root / "relations" / "parent-son.json",
        root / "relations" / "parent-son.txt",
    ]:
        if not path.exists():
            continue
        relation = "concept_prerequisite" if "prerequisite" in path.name else "concept_parent"
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                left, right = parts[0], parts[1]
                if left.startswith("K_") and right.startswith("K_"):
                    edges.append(_edge(left, "concept", relation, right, "concept", 0.7))
    return pd.DataFrame(edges, columns=["src_id", "src_type", "relation", "dst_id", "dst_type", "weight"])


def _load_prerequisite_pairs(root: Path) -> Dict[str, List[str]]:
    path = root / "additional_information" / "prerequisite_prediction.json"
    if not path.exists():
        return {}
    pairs: Dict[str, List[str]] = {}
    for row in _read_jsonl(path):
        if int(row.get("label", -1)) != 1:
            continue
        post = str(row.get("c2", "")).strip()
        pre = str(row.get("c1", "")).strip()
        if post and pre:
            pairs.setdefault(post, []).append(pre)
    return pairs


def _normalize_courses(
    rows: List[dict],
    course_concepts: Dict[str, set[str]],
    course_teacher: Dict[str, List[str]],
    course_school: Dict[str, List[str]],
    teacher_names: Dict[str, str],
    school_names: Dict[str, str],
    prereq_pairs: Dict[str, List[str]],
) -> pd.DataFrame:
    normalized: List[dict] = []
    for row in rows:
        course_id = str(row.get("id") or row.get("course_id") or row.get("core_id"))
        name = str(row.get("name") or row.get("course_name") or course_id)
        teacher_ids = course_teacher.get(course_id, [])
        school_ids = course_school.get(course_id, [])
        teacher_label = ";".join([teacher_names.get(tid, tid) for tid in teacher_ids]) or _infer_org_from_course_id(course_id)
        school_label = ";".join([school_names.get(sid, sid) for sid in school_ids]) or _infer_org_from_course_id(course_id)
        raw_fields = _coerce_list(row.get("field"))
        category = ";".join(map(str, raw_fields[:3])) if raw_fields else school_label
        concepts = sorted(course_concepts.get(course_id, set()))
        if not concepts:
            concepts = _concepts_from_text(name, str(row.get("prerequisites", "")), str(row.get("about", "")))
        prerequisites = _coerce_prerequisites(row.get("prerequisites"), prereq_pairs)
        normalized.append(
            {
                "course_id": course_id,
                "course_name": name,
                "category": category,
                "teacher": teacher_label,
                "school": school_label,
                "level": _infer_level(row),
                "concepts": ";".join(concepts[:80]),
                "prerequisites": ";".join(prerequisites[:30]),
                "description": _clean_html(str(row.get("about", "")))[:500],
            }
        )
    return pd.DataFrame(normalized).drop_duplicates("course_id")


def _normalize_user_interactions(rows: List[dict]) -> pd.DataFrame:
    records: List[dict] = []
    for row in rows:
        user_id = str(row.get("id") or row.get("user_id"))
        courses = _coerce_list(row.get("course_order"))
        enroll_times = _coerce_list(row.get("enroll_time"))
        for idx, course_id in enumerate(courses):
            if not course_id:
                continue
            raw_time = enroll_times[idx] if idx < len(enroll_times) else None
            records.append(
                {
                    "user_id": user_id,
                    "course_id": str(course_id),
                    "raw_time": raw_time,
                    "order_index": idx,
                    "watch_time": np.nan,
                }
            )
    interactions = pd.DataFrame(records)
    if interactions.empty:
        return pd.DataFrame(columns=["user_id", "course_id", "timestamp", "watch_time"])
    parsed = pd.to_datetime(interactions["raw_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    timestamps = (parsed.astype("int64") // 1_000_000_000).astype("float64")
    interactions["timestamp"] = timestamps.where(parsed.notna(), interactions["order_index"]).astype("int64")
    interactions = interactions.drop(columns=["raw_time", "order_index"])
    interactions = interactions.drop_duplicates(["user_id", "course_id", "timestamp"])
    return interactions.sort_values(["user_id", "timestamp"])


def _coerce_list(value: object) -> List:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, tuple):
            return list(parsed)
    except (SyntaxError, ValueError):
        pass
    if ";" in text:
        return [part.strip() for part in text.split(";") if part.strip()]
    return [text]


def _coerce_prerequisites(value: object, prereq_pairs: Dict[str, List[str]]) -> List[str]:
    values = [str(item).strip() for item in _coerce_list(value) if str(item).strip()]
    if len(values) == 1 and values[0] in {"无", "无先修要求", "None", "none", "nan"}:
        return []
    course_like = [item for item in values if item.startswith("C_")]
    return course_like


def _concepts_from_text(*parts: str) -> List[str]:
    text = " ".join(parts)
    text = _clean_html(text)
    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9_+#.-]{1,}", text)
    stop = {"课程", "学习", "介绍", "基础", "学生", "能力", "知识", "掌握", "了解", "通过", "本课程"}
    concepts = []
    for token in tokens:
        if token in stop:
            continue
        if token not in concepts:
            concepts.append(token)
        if len(concepts) >= 20:
            break
    return concepts


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _infer_org_from_course_id(course_id: str) -> str:
    match = re.match(r"C_course-v1:([^+]+)\+", course_id)
    if match:
        return match.group(1)
    if ":" in course_id:
        return course_id.split(":", 1)[0]
    return "unknown"


def _infer_level(row: dict) -> int:
    text = f"{row.get('name', '')} {row.get('about', '')} {row.get('prerequisites', '')}"
    if re.search(r"高级|进阶|Advanced|III|3", text, flags=re.IGNORECASE):
        return 3
    if re.search(r"中级|提高|Intermediate|II|2", text, flags=re.IGNORECASE):
        return 2
    return 1


def build_kg_edges(courses: pd.DataFrame) -> pd.DataFrame:
    edges: List[dict] = []

    for row in courses.itertuples(index=False):
        course_id = str(row.course_id)
        category = str(row.category)
        teacher = str(row.teacher)
        edges.append(_edge(course_id, "course", "has_category", category, "category", 1.0))
        edges.append(_edge(course_id, "course", "taught_by", teacher, "teacher", 1.0))
        for concept in _split_semicolon(getattr(row, "concepts", "")):
            edges.append(_edge(course_id, "course", "has_concept", concept, "concept", 1.0))
        for prereq in _split_semicolon(getattr(row, "prerequisites", "")):
            edges.append(_edge(prereq, "course", "prerequisite_of", course_id, "course", 1.2))

    course_rows = list(courses.itertuples(index=False))
    for i, left in enumerate(course_rows):
        left_concepts = set(_split_semicolon(getattr(left, "concepts", "")))
        for right in course_rows[i + 1 :]:
            right_concepts = set(_split_semicolon(getattr(right, "concepts", "")))
            if left.category == right.category:
                edges.append(_edge(left.course_id, "course", "same_category", right.course_id, "course", 0.4))
                edges.append(_edge(right.course_id, "course", "same_category", left.course_id, "course", 0.4))
            if left.teacher == right.teacher:
                edges.append(_edge(left.course_id, "course", "same_teacher", right.course_id, "course", 0.5))
                edges.append(_edge(right.course_id, "course", "same_teacher", left.course_id, "course", 0.5))
            overlap = left_concepts & right_concepts
            if len(overlap) >= 2:
                weight = min(1.0, 0.25 * len(overlap))
                edges.append(_edge(left.course_id, "course", "concept_cooccur", right.course_id, "course", weight))
                edges.append(_edge(right.course_id, "course", "concept_cooccur", left.course_id, "course", weight))

    return pd.DataFrame(edges).drop_duplicates()


def _edge(src: str, src_type: str, relation: str, dst: str, dst_type: str, weight: float) -> dict:
    return {
        "src_id": str(src),
        "src_type": src_type,
        "relation": relation,
        "dst_id": str(dst),
        "dst_type": dst_type,
        "weight": float(weight),
    }


def leave_one_out_split(interactions: pd.DataFrame) -> Dict[str, dict]:
    splits: Dict[str, dict] = {}
    ordered = interactions.sort_values(["user_id", "timestamp"])
    for user_id, group in ordered.groupby("user_id"):
        sequence = group["course_id"].astype(str).tolist()
        if len(sequence) < 3:
            continue
        splits[str(user_id)] = {
            "train": sequence[:-2],
            "valid": sequence[-2],
            "test": sequence[-1],
            "full": sequence,
        }
    return splits


def course_concept_map(courses: pd.DataFrame) -> Dict[str, set[str]]:
    return {
        str(row.course_id): set(_split_semicolon(getattr(row, "concepts", "")))
        for row in courses.itertuples(index=False)
    }


def sequence_lengths(interactions: pd.DataFrame) -> pd.Series:
    return interactions.groupby("user_id")["course_id"].size()


def sparsity(interactions: pd.DataFrame, n_users: int, n_items: int) -> float:
    denom = max(n_users * n_items, 1)
    return 1.0 - interactions[["user_id", "course_id"]].drop_duplicates().shape[0] / denom


def iter_train_sequences(splits: Dict[str, dict]) -> Iterable[List[str]]:
    for split in splits.values():
        seq = split["train"]
        if seq:
            yield seq
