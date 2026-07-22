from __future__ import annotations

import csv
import re
import shutil
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "yolo" / "configs"
PROXY_TRAIN_LIST = CONFIG_ROOT / "proxy_train.txt"
PROXY_VALID_LIST = CONFIG_ROOT / "proxy_valid.txt"
SCREENING_COMPARISON = PROJECT_ROOT / "training_outputs" / "screening_comparison.csv"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "valid", "test")
ATTEMPT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
PROCESSED_STEM_PATTERN = re.compile(
    r"^(?P<stem>.+)_processed_k[^_]+_iter[^_]+$",
    re.IGNORECASE,
)


def import_yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("缺少 PyYAML，请先执行：pip install pyyaml") from exc
    return yaml


def read_yaml(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"YAML 文件不存在：{path}")
    data = import_yaml().safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是映射：{path}")
    return data


def write_yaml(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = import_yaml().safe_dump(
        dict(data), allow_unicode=True, sort_keys=False, default_flow_style=False
    )
    path.write_text(text, encoding="utf-8")


def validate_attempt_name(name: str) -> str:
    name = name.strip()
    if not ATTEMPT_PATTERN.fullmatch(name):
        raise ValueError(
            "attempt 名称只能包含字母、数字、下划线和连字符，且必须以字母或数字开头。"
        )
    return name


def attempt_paths(attempt: str) -> dict[str, Path]:
    attempt = validate_attempt_name(attempt)
    data_root = PROJECT_ROOT / "data" / "yolo_inputs" / attempt
    output_root = PROJECT_ROOT / "training_outputs" / attempt
    return {
        "data": data_root,
        "data_yaml": CONFIG_ROOT / ("data_{}.yaml".format(attempt)),
        "output": output_root,
        "training": output_root / "training",
        "evaluation": output_root / "evaluation",
        "weights": output_root / "weights",
        "metrics": output_root / "metrics",
        "error_analysis": output_root / "error_analysis",
        "screening": output_root / "screening",
        "baseline_inference": output_root / "screening" / "baseline_inference",
        "proxy_training": output_root / "proxy_training",
    }


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a project-relative path without requiring that it already exists."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_weights_path(cfg: Mapping[str, Any], value: Any) -> Path:
    """Resolve a weight path, including symbolic references such as baseline_weights."""
    reference = str(value).strip()
    if reference in cfg:
        reference = str(cfg[reference]).strip()
    path = resolve_project_path(reference)
    if not path.is_file():
        raise FileNotFoundError(f"权重文件不存在：{path}")
    return path


def ensure_within(path: Path, parent: Path, *, allow_equal: bool = True) -> Path:
    resolved = path.resolve()
    root = parent.resolve()
    if (allow_equal and resolved == root) or root in resolved.parents:
        return resolved
    raise ValueError(f"拒绝访问限定目录之外的路径：{resolved}")


def configured_data_yaml(cfg: Mapping[str, Any], paths: Mapping[str, Path]) -> Path:
    """Return the configured attempt data YAML without creating dataset files."""
    value = cfg.get("data_yaml", paths["data_yaml"])
    path = resolve_project_path(str(value))
    return ensure_within(path, PROJECT_ROOT)


def remove_tree_within(path: Path, parent: Path) -> None:
    target = ensure_within(path, parent, allow_equal=False)
    if target.exists():
        shutil.rmtree(target)


def create_attempt_directories(attempt: str) -> dict[str, Path]:
    paths = attempt_paths(attempt)
    for key in ("training", "weights"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def load_attempt_config(config_path: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = ensure_within(path, PROJECT_ROOT)
    cfg = read_yaml(path)
    required = (
        "attempt_name",
        "data_yaml",
        "model",
        "epochs",
        "imgsz",
        "batch",
        "device",
        "seed",
        "workers",
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise KeyError(f"配置缺少字段：{', '.join(missing)}")
    cfg["attempt_name"] = validate_attempt_name(str(cfg["attempt_name"]))
    return path, cfg


def normalize_split(split: str) -> str:
    value = split.strip().lower()
    if value in {"val", "validation"}:
        value = "valid"
    if value not in SPLITS:
        raise ValueError("split 必须是 train、valid 或 test。")
    return value


def names_from_data_yaml(data: Mapping[str, Any]) -> list[str]:
    raw = data.get("names")
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, dict):
        try:
            return [str(raw[key]) for key in sorted(raw, key=lambda item: int(item))]
        except (TypeError, ValueError) as exc:
            raise ValueError("names 字典的键必须可转换为整数。") from exc
    raise ValueError("data.yaml 必须包含列表或字典形式的 names。")


def generated_data_yaml(source: Mapping[str, Any]) -> dict[str, Any]:
    names = names_from_data_yaml(source)
    result: dict[str, Any] = {
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    for key, value in source.items():
        if key not in {"train", "val", "valid", "test", "nc", "names", "path"}:
            result[key] = value
    return result


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name.lower(),
    )


def list_labels(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".txt"),
        key=lambda path: path.name.lower(),
    )


def duplicate_stems(paths: Iterable[Path]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        grouped.setdefault(path.stem.casefold(), []).append(path)
    return {stem: items for stem, items in grouped.items() if len(items) > 1}


def normalized_image_stem(image_stem: str, label_stems: set[str]) -> str:
    """Map a processed image stem to an existing label stem in memory only."""
    exact = image_stem.casefold()
    if exact in label_stems:
        return exact
    match = PROCESSED_STEM_PATTERN.fullmatch(image_stem)
    if match:
        restored = match.group("stem").casefold()
        if restored in label_stems:
            return restored
    return exact


def label_path_for_image(image: Path, label_dir: Path) -> Path:
    labels = {path.stem.casefold(): path for path in list_labels(label_dir)}
    stem = normalized_image_stem(image.stem, set(labels))
    path = labels.get(stem)
    if path is None:
        raise FileNotFoundError(f"图片没有匹配标签：{image}")
    return path


def inspect_dataset_split(data_root: Path, split: str) -> dict[str, Any]:
    split = normalize_split(split)
    image_dir = data_root / split / "images"
    label_dir = data_root / split / "labels"
    images = list_images(image_dir)
    labels = list_labels(label_dir)
    label_by_stem = {path.stem.casefold(): path for path in labels}
    label_stems = set(label_by_stem)
    grouped_images: dict[str, list[Path]] = {}
    for image in images:
        stem = normalized_image_stem(image.stem, label_stems)
        grouped_images.setdefault(stem, []).append(image)
    image_by_stem = {stem: paths[0] for stem, paths in grouped_images.items()}
    label_by_image = {
        image: label_by_stem[stem]
        for stem, matched_images in grouped_images.items()
        if stem in label_by_stem
        for image in matched_images
    }
    return {
        "split": split,
        "image_dir": image_dir,
        "label_dir": label_dir,
        "images": images,
        "labels": labels,
        "missing_labels": [image_by_stem[key] for key in sorted(image_by_stem.keys() - label_by_stem.keys())],
        "missing_images": [label_by_stem[key] for key in sorted(label_by_stem.keys() - image_by_stem.keys())],
        "duplicate_images": {stem: paths for stem, paths in grouped_images.items() if len(paths) > 1},
        "duplicate_labels": duplicate_stems(labels),
        "empty_labels": [path for path in labels if path.stat().st_size == 0],
        "matched_stems": set(image_by_stem),
        "label_by_image": label_by_image,
    }


def validate_dataset(data_root: Path, splits: Iterable[str], *, require_images: bool = True) -> list[dict[str, Any]]:
    reports = [inspect_dataset_split(data_root, split) for split in splits]
    problems: list[str] = []
    for report in reports:
        split = report["split"]
        if require_images and not report["images"]:
            problems.append(f"{split}：没有图片")
        if report["missing_labels"]:
            problems.append(f"{split}：{len(report['missing_labels'])} 张图片缺少标签")
        if report["missing_images"]:
            problems.append(f"{split}：{len(report['missing_images'])} 个标签缺少同 stem 图片")
        if report["duplicate_images"]:
            problems.append(f"{split}：存在 {len(report['duplicate_images'])} 组重复图片 stem")
        if report["duplicate_labels"]:
            problems.append(f"{split}：存在 {len(report['duplicate_labels'])} 组重复标签 stem")
        if report["empty_labels"]:
            print(f"提示：{split} 中有 {len(report['empty_labels'])} 个空标签文件（按负样本保留）。")

    stems_by_split = {
        report["split"]: set(report["matched_stems"])
        for report in reports
    }
    split_names = list(stems_by_split)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlap = stems_by_split[left] & stems_by_split[right]
            if overlap:
                problems.append(f"{left} 与 {right}：存在 {len(overlap)} 个跨 split 重复图片 stem")
    if problems:
        raise RuntimeError("数据完整性检查失败：\n- " + "\n- ".join(problems))
    return reports


@contextmanager
def mapped_ultralytics_labels(reports: Iterable[Mapping[str, Any]]) -> Iterator[None]:
    """Temporarily give Ultralytics explicit processed-image label paths."""
    lookup: dict[str, Path] = {}
    for report in reports:
        for image, label in report["label_by_image"].items():
            key = str(Path(image).resolve()).casefold()
            if key in lookup:
                raise RuntimeError(f"数据检查结果中图片重复：{image}")
            lookup[key] = Path(label).resolve()

    from ultralytics.data import dataset as dataset_module
    from ultralytics.data import utils as data_utils_module

    def mapped_paths(image_paths: list[str]) -> list[str]:
        labels: list[str] = []
        for raw in image_paths:
            label = lookup.get(str(Path(raw).resolve()).casefold())
            if label is None:
                raise KeyError(f"图片不在当前 attempt 的 stem 映射中：{raw}")
            labels.append(str(label))
        return labels

    def no_cache_load(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("强制忽略标签缓存，使原始数据保持只读。")

    def no_cache_save(prefix: str, path: Path, cache: dict[str, Any], version: str) -> None:
        # Ultralytics later removes this required in-memory field. Do not write
        # the cache file, but preserve its internal dictionary contract.
        cache["version"] = version

    patches: list[tuple[Any, str, Any]] = []
    for module, attribute, replacement in (
        (dataset_module, "img2label_paths", mapped_paths),
        (data_utils_module, "img2label_paths", mapped_paths),
        (dataset_module, "load_dataset_cache_file", no_cache_load),
        (dataset_module, "save_dataset_cache_file", no_cache_save),
        (data_utils_module, "load_dataset_cache_file", no_cache_load),
        (data_utils_module, "save_dataset_cache_file", no_cache_save),
    ):
        if hasattr(module, attribute):
            patches.append((module, attribute, getattr(module, attribute)))
            setattr(module, attribute, replacement)
    try:
        yield
    finally:
        for module, attribute, original in reversed(patches):
            setattr(module, attribute, original)


def parse_yolo_label(path: Path, class_count: int) -> list[dict[str, float | int]]:
    boxes: list[dict[str, float | int]] = []
    errors: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"第 {line_number} 行不是 5 列")
            continue
        try:
            class_id = int(parts[0])
            x, y, width, height = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"第 {line_number} 行包含无效数字")
            continue
        if not 0 <= class_id < class_count:
            errors.append(f"第 {line_number} 行类别编号 {class_id} 越界")
        if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)):
            errors.append(f"第 {line_number} 行坐标不在 [0, 1] 内")
        if width <= 0.0 or height <= 0.0:
            errors.append(f"第 {line_number} 行宽高必须大于 0")
        boxes.append({"class_id": class_id, "x": x, "y": y, "width": width, "height": height})
    if errors:
        raise ValueError(f"标签格式错误：{path}\n" + "\n".join(errors))
    return boxes


def yolo_to_xyxy(box: Mapping[str, float | int], image_width: int, image_height: int) -> tuple[float, float, float, float]:
    center_x = float(box["x"]) * image_width
    center_y = float(box["y"]) * image_height
    width = float(box["width"]) * image_width
    height = float(box["height"]) * image_height
    return (
        center_x - width / 2,
        center_y - height / 2,
        center_x + width / 2,
        center_y + height / 2,
    )


def box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def require_empty_directory(path: Path, description: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"{description} 已包含文件，为避免覆盖已终止：{path}")


def import_yolo() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("缺少 Ultralytics，请先执行：pip install ultralytics") from exc
    return YOLO
