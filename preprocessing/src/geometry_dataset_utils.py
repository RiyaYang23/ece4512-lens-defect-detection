"""Dataset discovery, Unicode-safe I/O, and YOLO indexing for Stage 1 geometry."""

import csv
import glob
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


LOGGER = logging.getLogger("lens_defect.stage1")


class WarningRecorder:
    def __init__(self):
        self.messages = []

    def warn(self, message):
        text = str(message)
        self.messages.append(text)
        LOGGER.warning(text)


def load_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("YAML root must be a mapping: {}".format(path))
    return data


def configured_path(value, config_dir):
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else Path(config_dir) / path).resolve()


def normalise_class_names(raw_names):
    if isinstance(raw_names, list):
        return [str(item) for item in raw_names]
    if isinstance(raw_names, dict):
        return [str(value) for _, value in sorted(
            ((int(key), value) for key, value in raw_names.items()), key=lambda item: item[0]
        )]
    raise ValueError("data.yaml names must be a list or mapping")


def load_class_mapping(path):
    config = load_yaml(path)
    mapping = dict(config["class_to_morphology"])
    valid = set(config["valid_morphology_groups"])
    unknown = str(config.get("unknown_class_policy", "ignore"))
    if unknown not in valid or set(mapping.values()) - valid:
        raise ValueError("Invalid morphology mapping")
    return mapping, unknown


def _resolve_source(dataset_yaml, dataset_config, split, raw_source):
    base = Path(dataset_yaml).parent.resolve()
    aliases = {"valid": "val", "val": "valid"}
    raw = str(raw_source).replace("\\", "/")
    # str.removeprefix() is only available in Python 3.9+.  Keep Stage 1
    # compatible with the Python 3.8 runtime used by the ``dip`` environment.
    raw_without_parent = raw[3:] if raw.startswith("../") else raw
    candidates = [(base / raw).resolve(), (base / raw_without_parent).resolve()]
    actual_split = "valid" if split == "val" else split
    candidates.append((base / actual_split / "images").resolve())
    configured_root = dataset_config.get("path")
    if configured_root:
        root = Path(str(configured_root)).expanduser()
        root = root if root.is_absolute() else (base / root)
        candidates.insert(0, (root / raw).resolve())
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def discover_images(dataset_yaml, dataset_config, options, warnings):
    extensions = {str(item).lower() for item in options["image_extensions"]}
    recursive = bool(options.get("recursive_image_search", True))
    rows, seen = [], set()
    for output_split in [str(item) for item in options["splits"]]:
        yaml_keys = (output_split, "val") if output_split == "valid" else (output_split,)
        yaml_key = next((key for key in yaml_keys if key in dataset_config), None)
        if yaml_key is None:
            warnings.warn("data.yaml does not define split: {}".format(output_split))
            continue
        raw_sources = dataset_config[yaml_key]
        sources = raw_sources if isinstance(raw_sources, list) else [raw_sources]
        for raw_source in sources:
            source = _resolve_source(dataset_yaml, dataset_config, output_split, raw_source)
            if any(char in str(source) for char in "*?["):
                paths = [Path(item).resolve() for item in glob.glob(str(source), recursive=recursive)]
                root = source.parent
            elif source.is_dir():
                paths = list(source.rglob("*") if recursive else source.glob("*"))
                root = source
            elif source.is_file():
                paths, root = [source], source.parent
            else:
                warnings.warn("Image source does not exist: {}".format(source))
                continue
            for path in sorted(paths):
                if not path.is_file() or path.suffix.lower() not in extensions:
                    continue
                key = (output_split, str(path).lower())
                if key in seen:
                    continue
                seen.add(key)
                try:
                    relative = path.relative_to(root)
                except ValueError:
                    relative = Path(path.name)
                rows.append({"split": output_split, "image_path": path.resolve(),
                             "relative_path": relative})
    return sorted(rows, key=lambda row: (row["split"], str(row["relative_path"])))


def read_bgr_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3:
        raise ValueError("OpenCV cannot decode BGR image: {}".format(path))
    return image


def make_image_id(split, relative_path):
    return "{}/{}".format(split, Path(relative_path).with_suffix("").as_posix())


def make_label_path(labels_root, split, relative_path):
    actual_split = "valid" if split == "val" else split
    return Path(labels_root) / actual_split / "labels" / Path(relative_path).with_suffix(".txt")


def round_value(value, decimals=6):
    return round(float(value), int(decimals))


def parse_yolo_label(label_path, image_id, split, width, height, class_names,
                     class_mapping, unknown_policy, warnings):
    rows, label_path = [], Path(label_path)
    if not label_path.exists():
        return rows, "missing"
    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        warnings.warn("Cannot read label {}: {}".format(label_path, exc))
        return rows, "read_error"
    for line_number, raw in enumerate(lines, 1):
        fields = raw.strip().split()
        if not fields:
            continue
        try:
            class_id = int(fields[0])
            xc, yc, nw, nh = [float(value) for value in fields[1:5]]
        except (ValueError, IndexError) as exc:
            warnings.warn("Invalid label line {}:{}: {}".format(label_path, line_number, exc))
            continue
        if not all(math.isfinite(value) for value in (xc, yc, nw, nh)) or nw <= 0 or nh <= 0:
            continue
        if not 0 <= class_id < len(class_names):
            continue
        raw_box = ((xc - nw / 2) * width, (yc - nh / 2) * height,
                   (xc + nw / 2) * width, (yc + nh / 2) * height)
        x1, y1, x2, y2 = (min(max(raw_box[0], 0.0), float(width)),
                          min(max(raw_box[1], 0.0), float(height)),
                          min(max(raw_box[2], 0.0), float(width)),
                          min(max(raw_box[3], 0.0), float(height)))
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = class_names[class_id]
        rows.append({
            "annotation_id": "{}:ann{:06d}".format(image_id, line_number),
            "image_id": image_id, "split": split, "class_id": class_id,
            "class_name": class_name,
            "morphology_group": class_mapping.get(class_name, unknown_policy),
            "x1": round_value(x1), "y1": round_value(y1),
            "x2": round_value(x2), "y2": round_value(y2),
            "source_label_path": str(label_path), "source_line_number": line_number,
        })
    return rows, "present"


def write_csv(path, rows, fieldnames):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
