"""Stage 2: full-frame bright-defect residual response extraction."""

import csv
import gc
import hashlib
import json
import logging
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from geometry_dataset_utils import configured_path, load_yaml, round_value, write_csv

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


LOGGER = logging.getLogger("lens_defect.stage2_defect_response")
RESPONSE_KEYS = ("base", "small", "texture")
CACHE_SCHEMA_VERSION = 3

INDEX_FIELDS = [
    "image_id", "input_split", "split", "artifact_id", "original_image_path",
    "lens_mask_path", "inner_mask_path", "clean_residual_response_path",
    "estimated_background_path", "raw_residual_response_path",
    "source_width", "source_height", "output_width", "output_height",
    "coordinate_mode", "processing_status", "error_message",
]

SUMMARY_FIELDS = [
    "image_id", "input_split", "split", "artifact_id", "original_image_path",
    "clean_residual_response_path", "source_width", "source_height", "output_width",
    "output_height", "diameter", "diameter_method", "analysis_geometry_method",
    "analysis_pixel_count", "gaussian_sigma", "gaussian_kernel_size",
    "texture_window_size", "artifact_pixel_count", "rim_artifact_pixel_count",
    "fixture_artifact_pixel_count", "valid_response_pixel_count",
    "high_seed_pixel_count", "low_support_pixel_count", "hysteresis_pixel_count",
    "component_count_before_quality", "component_count_after_quality",
    "final_defect_pixel_count", "response_nonzero_pixel_count", "response_max",
    "load_seconds",
    "gaussian_seconds", "response_seconds", "input_load_seconds",
    "response_compute_seconds", "cache_write_seconds", "cache_read_seconds",
    "normalization_seconds", "fusion_seconds", "artifact_seconds", "save_seconds",
    "total_seconds", "response_source", "cache_reused", "slow_image_warning",
    "failure_stage", "processing_status", "error_message",
]


def _announce_start(message):
    print(message, flush=True)
    return time.perf_counter()


def _announce_done(message, started):
    print("{} completed in {:.2f}s".format(message, time.perf_counter() - started), flush=True)


def _require_progress_dependency(config):
    if bool(config["progress"]["enabled"]) and tqdm is None:
        raise RuntimeError(
            "Stage 2 progress.enabled is true but tqdm is not installed. "
            "Install it manually with: pip install tqdm"
        )


def _progress(total, description, config):
    if tqdm is None:
        return None
    return tqdm(
        total=int(total),
        desc=str(description),
        unit="image",
        disable=not bool(config["progress"]["enabled"]),
        leave=bool(config["progress"]["leave_split_bars"]),
        dynamic_ncols=True,
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| "
            "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
        ),
    )


def _progress_update(bar, record, success, errors, warning_count, config):
    if bar is None:
        return
    postfix = {
        "success": int(success), "error": int(errors),
        "warning": int(warning_count),
    }
    if bool(config["progress"]["show_image_name"]):
        postfix["image_id"] = record["image_id"]
    bar.set_postfix(postfix, refresh=False)
    bar.update(1)


def _close_progress(bar):
    if bar is not None:
        bar.close()


def _verbose_step(config, record, step):
    if bool(config["progress"]["verbose_image_steps"]):
        LOGGER.info("[%s] %s", record["image_id"], step)


def _configure_opencv(config):
    cv2.setUseOptimized(True)
    threads = config["performance"].get("opencv_threads")
    if threads is not None:
        threads = int(threads)
        if threads <= 0:
            raise ValueError("performance.opencv_threads must be null or a positive integer")
        cv2.setNumThreads(threads)


def _read_stage1_rows(path, config):
    columns = config["input"]["columns"]
    required = {
        str(columns[key])
        for key in (
            "image_id", "split", "image_path", "lens_mask_path",
            "inner_mask_path", "source_width", "source_height", "roi_width",
            "roi_height", "crop_x1", "crop_y1", "crop_x2", "crop_y2",
            "scale_x", "scale_y", "resize_applied", "status",
        )
    }
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Stage 1 index is missing columns: {}".format(sorted(missing)))
        return list(reader)


def _resolve_stage1_path(value, stage1_dir):
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else stage1_dir / path).resolve()


def _read_gray_mask(path, description):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise ValueError("Cannot decode {}: {}".format(description, path))
    return image


def _read_bgr(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3:
        raise ValueError("Cannot decode source image: {}".format(path))
    return image


def _save_png(path, image, compression):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(
        ".png", image, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
    )
    if not success:
        raise IOError("OpenCV PNG encoding failed: {}".format(path))
    temporary = path.with_name(path.name + ".tmp")
    try:
        encoded.tofile(str(temporary))
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _first_non_cache_file(output_dir, cache_name):
    if not output_dir.exists():
        return None
    for child in output_dir.iterdir():
        if child.name == cache_name:
            continue
        if child.is_file():
            return child
        if child.is_dir():
            found = next((path for path in child.rglob("*") if path.is_file()), None)
            if found is not None:
                return found
    return None


def _prepare_output(config, config_dir):
    output_dir = configured_path(config["paths"]["output_dir"], config_dir)
    overwrite = bool(config["outputs"].get("overwrite", False))
    cache_name = str(config["performance"]["cache_directory_name"])
    if output_dir.exists():
        if overwrite:
            shutil.rmtree(output_dir)
        else:
            existing_file = _first_non_cache_file(output_dir, cache_name)
            if existing_file is not None:
                raise FileExistsError(
                    "Stage 2 output exists and overwrite is false: {}".format(
                        existing_file
                    )
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def _output_split(input_split, config):
    aliases = {
        str(key): str(value)
        for key, value in config["dataset"]["split_aliases"].items()
    }
    return aliases.get(str(input_split), str(input_split))


def _artifact_id(row, columns):
    stem = Path(str(row[columns["lens_mask_path"]])).stem
    return stem[:-len("_lens_mask")] if stem.endswith("_lens_mask") else Path(
        str(row[columns["image_path"]])
    ).stem


def _validate_full_frame_index(row, columns):
    source_width = int(row[columns["source_width"]])
    source_height = int(row[columns["source_height"]])
    roi_width = int(row[columns["roi_width"]])
    roi_height = int(row[columns["roi_height"]])
    if (source_width, source_height) != (roi_width, roi_height):
        raise ValueError("Stage 1 ROI is not full-frame")
    if int(float(row[columns["crop_x1"]])) != 0 or int(float(row[columns["crop_y1"]])) != 0:
        raise ValueError("Stage 1 crop origin is not (0, 0)")
    if int(float(row[columns["crop_x2"]])) != source_width:
        raise ValueError("Stage 1 crop_x2 does not equal source width")
    if int(float(row[columns["crop_y2"]])) != source_height:
        raise ValueError("Stage 1 crop_y2 does not equal source height")
    if abs(float(row[columns["scale_x"]]) - 1.0) > 1e-9:
        raise ValueError("Stage 1 scale_x is not 1.0")
    if abs(float(row[columns["scale_y"]]) - 1.0) > 1e-9:
        raise ValueError("Stage 1 scale_y is not 1.0")
    if str(row[columns["resize_applied"]]).strip().lower() not in ("false", "0", ""):
        raise ValueError("Stage 1 resize_applied is true")
    return source_width, source_height


def _record_from_stage1(row, stage1_dir, config):
    columns = config["input"]["columns"]
    required_status = str(config["input"]["required_status"])
    if str(row[columns["status"]]) != required_status:
        raise ValueError("Stage 1 status is not {}".format(required_status))
    source_width, source_height = _validate_full_frame_index(row, columns)
    source_mode = str(config["input"]["source_mode"])
    if source_mode != "original_image":
        raise ValueError(
            "New Stage 2 requires input.source_mode=original_image"
        )
    source_value = row[columns["image_path"]]
    input_split = str(row[columns["split"]])
    return {
        "image_id": str(row[columns["image_id"]]),
        "input_split": input_split,
        "split": _output_split(input_split, config),
        "artifact_id": _artifact_id(row, columns),
        "source_image_path": _resolve_stage1_path(source_value, stage1_dir),
        "lens_mask_path": _resolve_stage1_path(row[columns["lens_mask_path"]], stage1_dir),
        "inner_mask_path": _resolve_stage1_path(row[columns["inner_mask_path"]], stage1_dir),
        "source_width": source_width,
        "source_height": source_height,
    }


def _deduplicate_records(rows, stage1_dir, config, warnings):
    records = []
    records_by_id = {}
    allowed_splits = set(str(value) for value in config["dataset"]["output_splits"])
    for row in rows:
        try:
            record = _record_from_stage1(row, stage1_dir, config)
            if record["image_id"] in records_by_id:
                message = "Duplicate image_id skipped: {}".format(record["image_id"])
                warnings.append(message)
                LOGGER.warning(message)
                continue
            if record["split"] not in allowed_splits:
                message = "Unsupported output split skipped {}: {}".format(
                    record["image_id"], record["split"]
                )
                warnings.append(message)
                LOGGER.warning(message)
                continue
            records_by_id[record["image_id"]] = record
            records.append(record)
        except Exception as exc:
            message = "Stage 1 index row skipped: {}".format(exc)
            warnings.append(message)
            LOGGER.warning(message)
    return records, records_by_id


def _validate_path_scope(output_dir, stage1_dir, records, config, config_dir):
    output = Path(output_dir).resolve()
    project_root = configured_path(config["paths"]["project_root"], config_dir)
    outputs_root = configured_path(config["paths"]["outputs_root"], config_dir)
    dataset_root = configured_path(config["paths"]["dataset_root"], config_dir)
    stage1 = Path(stage1_dir).resolve()
    stage3 = configured_path(config["paths"]["stage3_output_dir"], config_dir)
    stage2_5_history = configured_path(
        config["paths"]["stage2_5_history_dir"], config_dir
    )
    if output in (project_root, outputs_root, dataset_root, stage1, stage3, stage2_5_history):
        raise ValueError("Unsafe Stage 2 output directory: {}".format(output))
    if output.parent != outputs_root:
        raise ValueError(
            "Stage 2 output must be a direct child of outputs_root: {}".format(
                outputs_root
            )
        )
    if project_root not in output.parents:
        raise ValueError("Stage 2 output must remain inside the project root")
    for protected in (dataset_root, stage1, stage3, stage2_5_history):
        if protected == output or protected in output.parents or output in protected.parents:
            raise ValueError(
                "Stage 2 output overlaps protected path: {}".format(protected)
            )
    for record in records:
        for key in ("source_image_path", "lens_mask_path", "inner_mask_path"):
            source = Path(record[key]).resolve()
            if output == source or output in source.parents or source in output.parents:
                raise ValueError(
                    "Stage 2 output overlaps an input path: {}".format(source)
                )

def _build_split_index(records, split_order):
    records_by_split = {split: [] for split in split_order}
    for record in records:
        records_by_split[record["split"]].append(record)
    return records_by_split


def _diameter_from_mask(lens_mask, method):
    binary = lens_mask > 0
    area = int(np.count_nonzero(binary))
    if area <= 0:
        raise ValueError("lens_mask is empty")
    if str(method) == "equivalent_area":
        return 2.0 * math.sqrt(float(area) / math.pi)
    if str(method) == "bounding_box_max":
        _, _, width, height = cv2.boundingRect(binary.astype(np.uint8))
        return float(max(width, height))
    raise ValueError("Unsupported diameter method: {}".format(method))


def _odd_kernel(value, minimum=3):
    size = max(int(round(value)), int(minimum))
    return size if size % 2 == 1 else size + 1


def _fit_lens_geometry(lens_mask):
    binary = (lens_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) >= 5:
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        if axis_a > 0.0 and axis_b > 0.0:
            return {
                "method": "lens_mask_fitted_ellipse",
                "center_x": float(center_x), "center_y": float(center_y),
                "axis_a": float(axis_a), "axis_b": float(axis_b), "angle": float(angle),
            }
    (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
    if radius <= 0.0:
        return None
    diameter = 2.0 * float(radius)
    return {
        "method": "lens_mask_enclosing_circle",
        "center_x": float(center_x), "center_y": float(center_y),
        "axis_a": diameter, "axis_b": diameter, "angle": 0.0,
    }


def _elliptical_rho(shape, geometry):
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    dx = xx.astype(np.float32) - float(geometry["center_x"])
    dy = yy.astype(np.float32) - float(geometry["center_y"])
    angle = math.radians(float(geometry["angle"]))
    cosine, sine = math.cos(angle), math.sin(angle)
    rotated_x = cosine * dx + sine * dy
    rotated_y = -sine * dx + cosine * dy
    radius_x = max(float(geometry["axis_a"]) * 0.5, 1.0)
    radius_y = max(float(geometry["axis_b"]) * 0.5, 1.0)
    return np.sqrt(
        (rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2
    ).astype(np.float32)


def _boundary_safe_analysis(lens_mask, inner_mask, diameter, config):
    geometry = _fit_lens_geometry(lens_mask)
    geometry = geometry or {
        "method": "inner_mask_distance_transform",
        "center_x": "", "center_y": "", "axis_a": "", "axis_b": "", "angle": "",
    }
    if not bool(config["enabled"]):
        return (
            inner_mask.copy(), inner_mask.astype(np.float32), geometry
        )
    hard_width = float(config["hard_zero_width_pixels"])
    fade_width = float(config["fade_width_pixels"])
    if hard_width < 0.0 or fade_width <= 0.0:
        raise ValueError(
            "boundary_suppression requires hard_zero_width_pixels >= 0 "
            "and fade_width_pixels > 0"
        )
    distance = cv2.distanceTransform(
        inner_mask.astype(np.uint8), cv2.DIST_L2, 5
    ).astype(np.float32)
    edge_weight = np.clip(
        (distance - hard_width) / fade_width, 0.0, 1.0
    ).astype(np.float32)
    edge_weight[~inner_mask] = 0.0
    analysis_mask = inner_mask & (edge_weight > 0.0)
    if not np.any(analysis_mask):
        raise ValueError("Boundary-suppressed analysis_mask is empty")
    return analysis_mask, edge_weight, geometry

def _load_inputs(record, config):
    image = _read_bgr(record["source_image_path"])
    lens_image = _read_gray_mask(record["lens_mask_path"], "Stage 1 lens_mask")
    inner_image = _read_gray_mask(record["inner_mask_path"], "Stage 1 inner_mask")
    shape = image.shape[:2]
    if shape != lens_image.shape or shape != inner_image.shape:
        raise ValueError(
            "Full-frame size mismatch: image={}, lens_mask={}, inner_mask={}".format(
                shape, lens_image.shape, inner_image.shape
            )
        )
    if shape != (record["source_height"], record["source_width"]):
        raise ValueError("Decoded image size disagrees with Stage 1 index")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    del image
    lens_mask = lens_image > 0
    inner_mask = (inner_image > 0) & lens_mask
    del lens_image, inner_image
    if not np.any(lens_mask) or not np.any(inner_mask):
        raise ValueError("Stage 1 lens_mask or inner_mask is empty")
    diameter_method = str(config["diameter"]["method"])
    diameter = _diameter_from_mask(lens_mask, diameter_method)
    analysis_mask, edge_weight, geometry = _boundary_safe_analysis(
        lens_mask, inner_mask, diameter, config["boundary_suppression"]
    )
    if not np.any(analysis_mask):
        raise ValueError("Boundary-safe analysis_mask is empty")
    gray_float = np.ascontiguousarray(gray, dtype=np.float32)
    analysis_mask_float = np.ascontiguousarray(analysis_mask, dtype=np.float32)
    return {
        "shape": shape,
        "gray_float": gray_float,
        "analysis_mask_float": analysis_mask_float,
        "inner_mask": inner_mask,
        "analysis_mask": analysis_mask,
        "edge_weight": np.ascontiguousarray(edge_weight, dtype=np.float32),
        "diameter": diameter,
        "diameter_method": diameter_method,
        "analysis_geometry_method": geometry["method"],
    }


def _gaussian_bright_residual(gray_float, analysis_mask, mask_float, diameter, config):
    sigma = max(
        float(config["minimum_sigma"]), float(diameter) * float(config["sigma_ratio"])
    )
    kernel_size = _odd_kernel(
        2.0 * math.ceil(sigma * float(config["kernel_truncate"])) + 1.0
    )
    weighted = gray_float * mask_float
    numerator = cv2.GaussianBlur(
        weighted, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    denominator = cv2.GaussianBlur(
        mask_float, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    background = numerator / (denominator + float(config["epsilon"]))
    bright = np.maximum(gray_float - background, 0.0).astype(np.float32)
    bright[~analysis_mask] = 0.0
    background_display = background.astype(np.float32)
    background_display[~analysis_mask] = 0.0
    return bright, background_display, sigma, kernel_size


def _compute_base(inputs, config):
    bright, background, sigma, kernel_size = _gaussian_bright_residual(
        inputs["gray_float"], inputs["analysis_mask"],
        inputs["analysis_mask_float"], inputs["diameter"], config["gaussian"],
    )
    base_raw = (bright * inputs["edge_weight"]).astype(np.float32)
    base_raw[~inputs["analysis_mask"]] = 0.0
    diagnostics = {
        "estimated_background": np.clip(
            np.rint(background), 0, 255
        ).astype(np.uint8),
        "raw_residual_response": np.clip(
            np.rint(bright), 0, 255
        ).astype(np.uint8),
    }
    return base_raw, diagnostics, sigma, kernel_size


def _small_structure_response(base_raw, analysis_mask, radii):
    maximum = np.zeros(base_raw.shape, dtype=np.float32)
    for radius in [int(value) for value in radii]:
        if radius <= 0:
            raise ValueError("small_structure.radii must be positive")
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        opened = cv2.morphologyEx(
            base_raw, cv2.MORPH_OPEN, kernel, iterations=1
        )
        candidate = np.maximum(base_raw - opened, 0.0).astype(np.float32)
        candidate[~analysis_mask] = 0.0
        np.maximum(maximum, candidate, out=maximum)
    return maximum

def _local_standard_deviation(gray_float, mask, mask_float, window_size):
    kernel = (int(window_size), int(window_size))
    count = cv2.boxFilter(
        mask_float, cv2.CV_32F, kernel, normalize=False,
        borderType=cv2.BORDER_REFLECT101,
    )
    value_sum = cv2.boxFilter(
        gray_float * mask_float, cv2.CV_32F, kernel, normalize=False,
        borderType=cv2.BORDER_REFLECT101,
    )
    square_sum = cv2.boxFilter(
        gray_float * gray_float * mask_float, cv2.CV_32F, kernel,
        normalize=False, borderType=cv2.BORDER_REFLECT101,
    )
    safe_count = np.maximum(count, 1.0)
    mean = value_sum / safe_count
    result = np.sqrt(np.maximum(square_sum / safe_count - mean * mean, 0.0)).astype(np.float32)
    result[~mask] = 0.0
    return result


def _texture_response(inputs, base_raw, config):
    window_size = max(
        int(config["minimum_window_size"]),
        int(round(float(inputs["diameter"]) * float(config["window_ratio"]))),
    )
    if window_size % 2 == 0:
        window_size += 1
    local_std = _local_standard_deviation(
        inputs["gray_float"], inputs["analysis_mask"],
        inputs["analysis_mask_float"], window_size,
    )
    normalized_std = np.clip(
        local_std / float(config["local_std_scale"]), 0.0, 1.0
    ).astype(np.float32)
    base_unit = np.clip(
        base_raw / float(config["base_response_scale"]), 0.0, 1.0
    ).astype(np.float32)
    texture = normalized_std * base_unit
    texture[~inputs["analysis_mask"]] = 0.0
    return texture.astype(np.float32), window_size


def _compute_responses(inputs, base_raw, config):
    small = _small_structure_response(
        base_raw, inputs["analysis_mask"], config["small_structure"]["radii"]
    )
    texture, texture_window = _texture_response(inputs, base_raw, config["texture"])
    return {"base": base_raw, "small": small, "texture": texture}, texture_window


def _validate_response_bundle(bundle, record):
    shape = (record["source_height"], record["source_width"])
    if tuple(bundle["shape"]) != shape:
        raise ValueError("Response bundle shape does not match Stage 1 index")
    for mask_name in ("analysis_mask", "inner_mask"):
        mask = bundle[mask_name]
        if mask.shape != shape or mask.ndim != 2:
            raise ValueError("{} cache shape mismatch".format(mask_name))
    for key in RESPONSE_KEYS:
        response = bundle["responses"][key]
        if response.shape != shape or response.ndim != 2:
            raise ValueError("{} response shape mismatch".format(key))
        if response.dtype != np.float32:
            raise ValueError("{} response must be float32".format(key))
        if not np.all(np.isfinite(response)):
            raise ValueError("{} response contains non-finite values".format(key))
    for key in ("estimated_background", "raw_residual_response"):
        diagnostic = bundle["diagnostics"][key]
        if diagnostic.shape != shape or diagnostic.ndim != 2:
            raise ValueError("{} diagnostic shape mismatch".format(key))
        if diagnostic.dtype != np.uint8:
            raise ValueError("{} diagnostic must be uint8".format(key))


def _compute_raw_bundle(record, config):
    timing = {
        "input_load_seconds": 0.0,
        "gaussian_seconds": 0.0,
        "raw_response_seconds": 0.0,
    }
    started = time.perf_counter()
    inputs = _load_inputs(record, config)
    timing["input_load_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    base_raw, diagnostics, sigma, gaussian_kernel = _compute_base(inputs, config)
    timing["gaussian_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    responses, texture_window = _compute_responses(inputs, base_raw, config)
    timing["raw_response_seconds"] = time.perf_counter() - started
    bundle = {
        "shape": inputs["shape"],
        "inner_mask": inputs["inner_mask"],
        "analysis_mask": inputs["analysis_mask"],
        "responses": responses,
        "diagnostics": diagnostics,
        "diameter": inputs["diameter"],
        "diameter_method": inputs["diameter_method"],
        "analysis_geometry_method": inputs["analysis_geometry_method"],
        "gaussian_sigma": sigma,
        "gaussian_kernel_size": gaussian_kernel,
        "texture_window_size": texture_window,
    }
    _validate_response_bundle(bundle, record)
    return bundle, timing


def _cache_config_signature(config):
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_mode": config["input"]["source_mode"],
        "diameter": config["diameter"],
        "boundary_suppression": config["boundary_suppression"],
        "gaussian": config["gaussian"],
        "small_structure": config["small_structure"],
        "texture": config["texture"],
        "normalization": config["normalization"],
        "fusion": config["fusion"],
        "artifact_removal": config["artifact_removal"],
        "segmentation": config["segmentation"],
        "component_quality": config["component_quality"],
        "diagnostic_outputs": config["diagnostic_outputs"],
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _file_signature(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _record_source_signatures(record):
    return {
        "source_image": _file_signature(record["source_image_path"]),
        "lens_mask": _file_signature(record["lens_mask_path"]),
        "inner_mask": _file_signature(record["inner_mask_path"]),
    }


def _cache_metadata(record, bundle, config_signature):
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "config_signature": config_signature,
        "image_id": record["image_id"],
        "input_split": record["input_split"],
        "split": record["split"],
        "artifact_id": record["artifact_id"],
        "source_image_path": str(record["source_image_path"]),
        "lens_mask_path": str(record["lens_mask_path"]),
        "inner_mask_path": str(record["inner_mask_path"]),
        "source_width": record["source_width"],
        "source_height": record["source_height"],
        "shape": list(bundle["shape"]),
        "source_signatures": _record_source_signatures(record),
        "diameter": float(bundle["diameter"]),
        "diameter_method": str(bundle["diameter_method"]),
        "analysis_geometry_method": str(bundle["analysis_geometry_method"]),
        "gaussian_sigma": float(bundle["gaussian_sigma"]),
        "gaussian_kernel_size": int(bundle["gaussian_kernel_size"]),
        "texture_window_size": int(bundle["texture_window_size"]),
    }


def _cache_directory(output_dir, config):
    name = str(config["performance"]["cache_directory_name"])
    if not name or Path(name).is_absolute() or len(Path(name).parts) != 1:
        raise ValueError("performance.cache_directory_name must be one relative directory name")
    output = Path(output_dir).resolve()
    cache_dir = (output / name / "train").resolve()
    if output not in cache_dir.parents:
        raise ValueError("Train cache must remain inside the Stage 2 output directory")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _cache_path(cache_dir, record):
    digest = hashlib.sha256(record["image_id"].encode("utf-8")).hexdigest()[:12]
    return cache_dir / "{}_{}.npz".format(record["artifact_id"], digest)


def _write_train_cache(path, record, bundle, config_signature):
    metadata = _cache_metadata(record, bundle, config_signature)
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                base=bundle["responses"]["base"],
                small=bundle["responses"]["small"],
                texture=bundle["responses"]["texture"],
                estimated_background=bundle["diagnostics"]["estimated_background"],
                raw_residual_response=bundle["diagnostics"]["raw_residual_response"],
                analysis_mask_bits=np.packbits(bundle["analysis_mask"].reshape(-1)),
                inner_mask_bits=np.packbits(bundle["inner_mask"].reshape(-1)),
                metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
            )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_cache_metadata(metadata, record, config_signature):
    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "config_signature": config_signature,
        "image_id": record["image_id"],
        "input_split": record["input_split"],
        "split": record["split"],
        "artifact_id": record["artifact_id"],
        "source_image_path": str(record["source_image_path"]),
        "lens_mask_path": str(record["lens_mask_path"]),
        "inner_mask_path": str(record["inner_mask_path"]),
        "source_width": record["source_width"],
        "source_height": record["source_height"],
        "shape": [record["source_height"], record["source_width"]],
        "source_signatures": _record_source_signatures(record),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError("Cache metadata mismatch: {}".format(key))


def _unpack_mask(bits, shape, name):
    pixel_count = int(shape[0]) * int(shape[1])
    unpacked = np.unpackbits(np.asarray(bits, dtype=np.uint8))
    if unpacked.size < pixel_count:
        raise ValueError("{} cache bit array is too short".format(name))
    return unpacked[:pixel_count].reshape(shape).astype(bool)


def _load_train_cache(path, record, config_signature):
    required = {
        "base", "small", "texture", "estimated_background",
        "raw_residual_response", "analysis_mask_bits", "inner_mask_bits",
        "metadata",
    }
    with np.load(str(path), allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError("Cache is missing arrays: {}".format(sorted(missing)))
        metadata = json.loads(str(archive["metadata"].item()))
        _validate_cache_metadata(metadata, record, config_signature)
        shape = (record["source_height"], record["source_width"])
        responses = {}
        for key in RESPONSE_KEYS:
            array = archive[key]
            if array.dtype != np.float32:
                raise ValueError("Cached {} response is not float32".format(key))
            responses[key] = np.ascontiguousarray(array)
        bundle = {
            "shape": shape,
            "inner_mask": _unpack_mask(archive["inner_mask_bits"], shape, "inner_mask"),
            "analysis_mask": _unpack_mask(
                archive["analysis_mask_bits"], shape, "analysis_mask"
            ),
            "responses": responses,
            "diagnostics": {
                "estimated_background": np.ascontiguousarray(
                    archive["estimated_background"], dtype=np.uint8
                ),
                "raw_residual_response": np.ascontiguousarray(
                    archive["raw_residual_response"], dtype=np.uint8
                ),
            },
            "diameter": float(metadata["diameter"]),
            "diameter_method": str(metadata["diameter_method"]),
            "analysis_geometry_method": str(metadata["analysis_geometry_method"]),
            "gaussian_sigma": float(metadata["gaussian_sigma"]),
            "gaussian_kernel_size": int(metadata["gaussian_kernel_size"]),
            "texture_window_size": int(metadata["texture_window_size"]),
        }
    _validate_response_bundle(bundle, record)
    return bundle


def _new_cache_entry(path=None):
    return {
        "cache_path": path,
        "cache_reused": False,
        "input_load_seconds": 0.0,
        "gaussian_seconds": 0.0,
        "raw_response_seconds": 0.0,
        "cache_write_seconds": 0.0,
        "cache_read_seconds": 0.0,
        "normalization_seconds": 0.0,
    }


def _response_extrema(bundle, configured_ranges):
    extrema = {}
    mask = bundle["analysis_mask"]
    for key in RESPONSE_KEYS:
        range_minimum, range_maximum = configured_ranges[key]
        values = bundle["responses"][key][mask]
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError("{} response has no finite train pixels".format(key))
        values = np.clip(values, range_minimum, range_maximum)
        extrema[key] = (float(np.min(values)), float(np.max(values)))
    return extrema


def _maybe_collect(number, config):
    interval = int(config["performance"]["garbage_collect_interval"])
    if interval > 0 and number % interval == 0:
        gc.collect()


def _build_train_response_cache(
    train_records, output_dir, config, config_signature, warnings
):
    use_cache = bool(config["performance"]["cache_train_responses"])
    cache_dir = _cache_directory(output_dir, config) if use_cache else None
    configured_ranges = {
        key: tuple(float(value) for value in config["normalization"]["response_ranges"][key])
        for key in RESPONSE_KEYS
    }
    minima = {key: float("inf") for key in RESPONSE_KEYS}
    maxima = {key: -float("inf") for key in RESPONSE_KEYS}
    entries = {}
    usable_ids = []
    success = errors = compute_count = cache_read_count = 0
    started = time.perf_counter()
    bar = _progress(
        len(train_records), "Stage 2 [1/3] Build train response cache", config
    )
    try:
        for number, record in enumerate(train_records, 1):
            path = _cache_path(cache_dir, record) if use_cache else None
            entry = _new_cache_entry(path)
            bundle = None
            try:
                if path is not None and path.exists():
                    cache_started = time.perf_counter()
                    try:
                        bundle = _load_train_cache(path, record, config_signature)
                        entry["cache_read_seconds"] += time.perf_counter() - cache_started
                        entry["cache_reused"] = True
                        cache_read_count += 1
                    except Exception as exc:
                        message = "Invalid train cache will be rebuilt {}: {}".format(
                            record["image_id"], exc
                        )
                        warnings.append(message)
                        LOGGER.warning(message)
                        bundle = None
                if bundle is None:
                    bundle, timing = _compute_raw_bundle(record, config)
                    compute_count += 1
                    entry.update(timing)
                    if path is not None:
                        cache_started = time.perf_counter()
                        _write_train_cache(path, record, bundle, config_signature)
                        entry["cache_write_seconds"] = time.perf_counter() - cache_started
                extrema = _response_extrema(bundle, configured_ranges)
                for key in RESPONSE_KEYS:
                    minima[key] = min(minima[key], extrema[key][0])
                    maxima[key] = max(maxima[key], extrema[key][1])
                usable_ids.append(record["image_id"])
                entries[record["image_id"]] = entry
                success += 1
            except Exception as exc:
                errors += 1
                entries[record["image_id"]] = entry
                message = "Train cache build skipped {}: {}".format(record["image_id"], exc)
                warnings.append(message)
                LOGGER.warning(message)
            finally:
                bundle = None
                _progress_update(bar, record, success, errors, len(warnings), config)
                _maybe_collect(number, config)
    finally:
        _close_progress(bar)
    if not usable_ids:
        raise ValueError("No usable train images for normalization range pass")
    for key in RESPONSE_KEYS:
        if not math.isfinite(minima[key]) or not math.isfinite(maxima[key]):
            raise ValueError("Invalid train response range for {}".format(key))
    return {
        "minima": minima,
        "maxima": maxima,
        "usable_ids": set(usable_ids),
        "entries": entries,
        "cache_dir": cache_dir,
        "elapsed_seconds": time.perf_counter() - started,
        "response_compute_count": compute_count,
        "cache_read_count": cache_read_count,
    }


def _histogram_percentile(histogram, minimum, maximum, percentile):
    total = int(np.sum(histogram))
    if total <= 0:
        raise ValueError("Train normalization histogram is empty")
    target = float(percentile) / 100.0 * float(total)
    index = int(np.searchsorted(np.cumsum(histogram), target, side="left"))
    index = max(0, min(index, len(histogram) - 1))
    return float(minimum) + (float(index) + 0.5) / float(len(histogram)) * (
        float(maximum) - float(minimum)
    )


def _normalization_histogram_pass(
    train_records, cache_state, config, config_signature, warnings
):
    bins = int(config["normalization"]["histogram_bins"])
    if bins < 16:
        raise ValueError("normalization.histogram_bins must be at least 16")
    minima, maxima = cache_state["minima"], cache_state["maxima"]
    histograms = {key: np.zeros(bins, dtype=np.int64) for key in RESPONSE_KEYS}
    counts = {key: 0 for key in RESPONSE_KEYS}
    records = [
        record for record in train_records
        if record["image_id"] in cache_state["usable_ids"]
    ]
    used = []
    success = errors = compute_count = cache_read_count = 0
    started = time.perf_counter()
    bar = _progress(
        len(records), "Stage 2 [2/3] Compute train normalization", config
    )
    try:
        for number, record in enumerate(records, 1):
            entry = cache_state["entries"][record["image_id"]]
            bundle = None
            try:
                if entry["cache_path"] is not None:
                    read_started = time.perf_counter()
                    bundle = _load_train_cache(
                        entry["cache_path"], record, config_signature
                    )
                    read_seconds = time.perf_counter() - read_started
                    entry["cache_read_seconds"] += read_seconds
                    cache_read_count += 1
                else:
                    bundle, timing = _compute_raw_bundle(record, config)
                    compute_count += 1
                    for key, value in timing.items():
                        entry[key] += value
                normalization_started = time.perf_counter()
                mask = bundle["analysis_mask"]
                for key in RESPONSE_KEYS:
                    values = bundle["responses"][key][mask]
                    values = values[np.isfinite(values)]
                    values = np.clip(values, minima[key], maxima[key])
                    histogram, _ = np.histogram(
                        values, bins=bins, range=(minima[key], maxima[key])
                    )
                    histograms[key] += histogram.astype(np.int64)
                    counts[key] += int(values.size)
                entry["normalization_seconds"] += (
                    time.perf_counter() - normalization_started
                )
                used.append(record["image_id"])
                success += 1
            except Exception as exc:
                errors += 1
                message = "Normalization histogram skipped {}: {}".format(
                    record["image_id"], exc
                )
                warnings.append(message)
                LOGGER.warning(message)
            finally:
                bundle = None
                _progress_update(bar, record, success, errors, len(warnings), config)
                _maybe_collect(number, config)
    finally:
        _close_progress(bar)
    if not used:
        raise ValueError("No usable train images for normalization histogram pass")
    lower_percentile = float(config["normalization"]["lower_percentile"])
    upper_percentile = float(config["normalization"]["upper_percentile"])
    epsilon = float(config["normalization"]["epsilon"])
    parameters = {}
    for key in RESPONSE_KEYS:
        lower = _histogram_percentile(
            histograms[key], minima[key], maxima[key], lower_percentile
        )
        upper = _histogram_percentile(
            histograms[key], minima[key], maxima[key], upper_percentile
        )
        if upper <= lower + epsilon:
            raise ValueError("Train robust range is empty for response: {}".format(key))
        if not all(math.isfinite(value) for value in (lower, upper, minima[key], maxima[key])):
            raise ValueError("Non-finite normalization parameter for response: {}".format(key))
        parameters[key] = {
            "lower": lower, "upper": upper,
            "minimum": minima[key], "maximum": maxima[key],
            "finite_pixel_count": counts[key],
        }
    normalization = {
        "source_split": "train",
        "lower_percentile": lower_percentile,
        "upper_percentile": upper_percentile,
        "epsilon": epsilon,
        "histogram_bins": bins,
        "train_image_count_range_pass": len(cache_state["usable_ids"]),
        "train_image_count_histogram_pass": len(used),
        "responses": parameters,
    }
    return {
        "normalization": normalization,
        "elapsed_seconds": time.perf_counter() - started,
        "response_compute_count": compute_count,
        "cache_read_count": cache_read_count,
    }


def _normalize_response(response, mask, parameters, epsilon):
    source = np.asarray(response, dtype=np.float32)
    normalized = np.clip(
        (source - float(parameters["lower"]))
        / (float(parameters["upper"]) - float(parameters["lower"]) + epsilon),
        0.0, 1.0,
    ).astype(np.float32)
    normalized[~mask] = 0.0
    return normalized


def _validate_normalization_parameters(normalization):
    epsilon = float(normalization["epsilon"])
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Normalization epsilon must be finite and positive")
    for key in RESPONSE_KEYS:
        parameters = normalization["responses"][key]
        values = [
            float(parameters[name])
            for name in ("lower", "upper", "minimum", "maximum")
        ]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Non-finite normalization parameter for {}".format(key))
        if values[1] <= values[0] + epsilon:
            raise ValueError("Invalid normalization interval for {}".format(key))

def _fuse_responses(normalized, mask, config):
    weights = {
        "base": float(config["base_weight"]),
        "small": float(config["small_weight"]),
        "texture": float(config["texture_weight"]),
    }
    if any(value < 0.0 for value in weights.values()):
        raise ValueError("fusion weights must be nonnegative")
    base_response = normalized["base"]
    small_gated = np.sqrt(
        np.maximum(base_response * normalized["small"], 0.0)
    ).astype(np.float32)
    texture_gated = np.sqrt(
        np.maximum(base_response * normalized["texture"], 0.0)
    ).astype(np.float32)
    evidence = (
        weights["base"] * base_response
        + weights["small"] * small_gated
        + weights["texture"] * texture_gated
    ).astype(np.float32)
    evidence[~mask] = 0.0
    return evidence

def _inner_mask_diameter(mask):
    area = int(np.count_nonzero(mask))
    if area <= 0:
        raise ValueError("inner_mask is empty")
    return 2.0 * math.sqrt(float(area) / math.pi)


def _ellipse_kernel(radius):
    radius = max(0, int(radius))
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _morphological_reconstruction(seed, constraint):
    """Equivalent 8-neighbour binary reconstruction via constraint components."""
    constraint_bool = np.asarray(constraint, dtype=bool)
    if not np.any(constraint_bool):
        return np.zeros(constraint_bool.shape, dtype=bool)
    seed_bool = np.asarray(seed, dtype=bool) & constraint_bool
    if not np.any(seed_bool):
        return np.zeros(constraint_bool.shape, dtype=bool)
    component_count, labels = cv2.connectedComponents(
        constraint_bool.astype(np.uint8), connectivity=8
    )
    if component_count <= 1:
        return np.zeros(constraint_bool.shape, dtype=bool)
    seed_labels = np.unique(labels[seed_bool])
    seed_labels = seed_labels[seed_labels != 0]
    if seed_labels.size == 0:
        return np.zeros(constraint_bool.shape, dtype=bool)
    keep = np.zeros(component_count, dtype=bool)
    keep[seed_labels] = True
    return keep[labels]


def _evidence_hysteresis(evidence, valid_mask, config):
    if str(config["method"]) != "hysteresis":
        raise ValueError("segmentation.method must be hysteresis")
    low_threshold = float(config["low_threshold"])
    high_threshold = float(config["high_threshold"])
    connectivity = int(config["connectivity"])
    if not 0.0 <= low_threshold < high_threshold <= 1.0:
        raise ValueError(
            "segmentation thresholds must satisfy 0 <= low < high <= 1"
        )
    if connectivity != 8:
        raise ValueError("Stage 2 segmentation.connectivity must be 8")
    high_seed = valid_mask & (evidence >= high_threshold)
    low_support = valid_mask & (evidence >= low_threshold)
    reconstructed = _morphological_reconstruction(high_seed, low_support)
    return reconstructed, high_seed, low_support


def _component_axes(component):
    component_u8 = component.astype(np.uint8)
    contours, _ = cv2.findContours(
        component_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contour = max(contours, key=cv2.contourArea) if contours else None
    if contour is not None and len(contour) >= 5:
        _, axes, _ = cv2.fitEllipse(contour)
        major_axis = float(max(axes))
        minor_axis = max(float(min(axes)), 1.0)
        return major_axis, major_axis / minor_axis
    _, _, width, height = cv2.boundingRect(component_u8)
    major_axis = float(max(width, height))
    minor_axis = max(float(min(width, height)), 1.0)
    return major_axis, major_axis / minor_axis


def _component_quality_filter(candidate_mask, raw_response, config):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8
    )
    component_count = max(0, count - 1)
    if not bool(config["enabled"]):
        return candidate_mask.copy(), component_count, component_count
    kept = np.zeros(candidate_mask.shape, dtype=bool)
    kept_count = 0
    for label in range(1, count):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        component = labels[top:top + height, left:left + width] == label
        values = raw_response[top:top + height, left:left + width][component]
        if values.size == 0:
            continue
        peak_raw_response = float(np.max(values))
        mean_raw_response = float(np.mean(values))
        integrated_raw_response = float(np.sum(values, dtype=np.float64))
        major_axis, aspect_ratio = _component_axes(component)
        keep_component = (
            peak_raw_response >= float(config["strong_peak_threshold"])
            or (
                area >= int(config["minimum_supported_area"])
                and integrated_raw_response
                >= float(config["minimum_integrated_response"])
            )
            or (
                major_axis >= float(config["minimum_line_length"])
                and aspect_ratio >= float(config["minimum_line_aspect_ratio"])
            )
        )
        if keep_component:
            kept[top:top + height, left:left + width] |= component
            kept_count += 1
        _ = (
            width, height, mean_raw_response, integrated_raw_response,
            major_axis, aspect_ratio,
        )
    return kept, component_count, kept_count

def _robust_z_candidates(fused_raw, mask, config, epsilon):
    low_z = float(config["low_z"])
    high_z = float(config["high_z"])
    if low_z < 0.0 or high_z <= low_z:
        raise ValueError("artifact_removal requires 0 <= low_z < high_z")
    values = fused_raw[mask]
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = max(1.4826 * mad, float(epsilon))
    robust_z = np.zeros(fused_raw.shape, dtype=np.float32)
    robust_z[mask] = (fused_raw[mask] - center) / scale
    return mask & (robust_z >= low_z), mask & (robust_z >= high_z), center, scale


def _mask_bounds(mask):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("inner_mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _bottom_boundary(mask):
    boundary = np.zeros(mask.shape, dtype=bool)
    for x in np.flatnonzero(np.any(mask, axis=0)):
        ys = np.flatnonzero(mask[:, x])
        boundary[int(ys[-1]), int(x)] = True
    return boundary


def _reconstruct_artifacts(fused_raw, inner_mask, config, epsilon):
    diameter = _inner_mask_diameter(inner_mask)
    low_candidate, high_candidate, center, scale = _robust_z_candidates(
        fused_raw, inner_mask, config, epsilon
    )
    distance = cv2.distanceTransform(inner_mask.astype(np.uint8), cv2.DIST_L2, 5)
    rim_search_width = max(1.0, float(config["rim_search_width_ratio"]) * diameter)
    rim_seed_width = max(1.0, float(config["rim_seed_width_ratio"]) * diameter)
    if rim_seed_width > rim_search_width:
        raise ValueError("rim_seed_width_ratio must not exceed rim_search_width_ratio")
    rim_search_region = inner_mask & (distance <= rim_search_width)
    rim_seed = high_candidate & inner_mask & (distance <= rim_seed_width)
    rim_constraint = low_candidate.astype(np.uint8)
    closing_radius = max(0, int(config["rim_closing_radius"]))
    if closing_radius > 0:
        rim_constraint = cv2.morphologyEx(
            rim_constraint, cv2.MORPH_CLOSE, _ellipse_kernel(closing_radius)
        )
    rim_constraint = (rim_constraint > 0) & rim_search_region
    rim_artifact = _morphological_reconstruction(
        rim_seed & rim_constraint, rim_constraint
    )

    x0, y0, x1, y1 = _mask_bounds(inner_mask)
    lens_height, lens_width = y1 - y0 + 1, x1 - x0 + 1
    bottom_ratio = float(config["fixture_bottom_region_ratio"])
    seed_ratio = float(config["fixture_seed_height_ratio"])
    if not 0.0 < seed_ratio <= bottom_ratio <= 1.0:
        raise ValueError("Invalid fixture bottom/seed height ratios")
    bottom_start = y1 - max(1, int(math.ceil(lens_height * bottom_ratio))) + 1
    seed_start = y1 - max(1, int(math.ceil(lens_height * seed_ratio))) + 1
    bottom_region = np.zeros(inner_mask.shape, dtype=bool)
    bottom_region[max(y0, bottom_start):y1 + 1, :] = True
    bottom_region &= inner_mask
    fixture_seed_region = np.zeros(inner_mask.shape, dtype=bool)
    fixture_seed_region[max(y0, seed_start):y1 + 1, :] = True
    fixture_seed_region &= inner_mask
    fixture_constraint = low_candidate & bottom_region
    fixture_seed = high_candidate & fixture_seed_region & fixture_constraint
    fixture_reconstruction = _morphological_reconstruction(
        fixture_seed, fixture_constraint
    )

    inner_area = float(np.count_nonzero(inner_mask))
    bottom_boundary = _bottom_boundary(inner_mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        fixture_reconstruction.astype(np.uint8), connectivity=8
    )
    fixture_artifact = np.zeros(inner_mask.shape, dtype=bool)
    for label in range(1, count):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        component = labels[top:top + height, left:left + width] == label
        contact = int(np.count_nonzero(
            component & bottom_boundary[top:top + height, left:left + width]
        ))
        accepted = (
            area / inner_area >= float(config["fixture_min_area_ratio"])
            or width / float(lens_width) >= float(
                config["fixture_min_horizontal_span_ratio"]
            )
            or contact / float(lens_width) >= float(
                config["fixture_min_boundary_contact_ratio"]
            )
        )
        if accepted:
            fixture_artifact[top:top + height, left:left + width] |= component

    artifact_mask = rim_artifact | fixture_artifact
    safety_radius = max(0, int(round(float(config["safety_dilation_ratio"]) * diameter)))
    if safety_radius > 0 and np.any(artifact_mask):
        artifact_mask = (
            cv2.dilate(
                artifact_mask.astype(np.uint8), _ellipse_kernel(safety_radius), iterations=1
            ) > 0
        ) & inner_mask
    return artifact_mask, {
        "robust_center": center,
        "robust_scale": scale,
        "rim_artifact_pixel_count": int(np.count_nonzero(rim_artifact)),
        "fixture_artifact_pixel_count": int(np.count_nonzero(fixture_artifact)),
        "artifact_pixel_count": int(np.count_nonzero(artifact_mask)),
    }


def _empty_rows(record, output_path, diagnostic_paths):
    index = {field: "" for field in INDEX_FIELDS}
    index.update(
        image_id=record["image_id"], input_split=record["input_split"],
        split=record["split"], artifact_id=record["artifact_id"],
        original_image_path=str(record["source_image_path"]),
        lens_mask_path=str(record["lens_mask_path"]),
        inner_mask_path=str(record["inner_mask_path"]),
        clean_residual_response_path=str(output_path),
        estimated_background_path=str(
            diagnostic_paths.get("estimated_background", "")
        ),
        raw_residual_response_path=str(
            diagnostic_paths.get("raw_residual_response", "")
        ),
        source_width=record["source_width"],
        source_height=record["source_height"],
        coordinate_mode="source_full_frame",
        processing_status="processing", error_message="",
    )
    summary = {field: "" for field in SUMMARY_FIELDS}
    summary.update(
        image_id=record["image_id"], input_split=record["input_split"],
        split=record["split"], artifact_id=record["artifact_id"],
        original_image_path=str(record["source_image_path"]),
        clean_residual_response_path=str(output_path),
        processing_status="processing",
        error_message="", slow_image_warning=False, cache_reused=False,
    )
    return index, summary


def _process_record(
    record, output_path, diagnostic_paths, normalization, config,
    config_signature, cache_entry=None,
):
    final_started = time.perf_counter()
    index, summary = _empty_rows(record, output_path, diagnostic_paths)
    warnings = []
    stage = "loading_inputs"
    metrics = _new_cache_entry(cache_entry["cache_path"] if cache_entry else None)
    if cache_entry is not None:
        metrics.update(cache_entry)
    response_source = "cache" if cache_entry and cache_entry["cache_path"] else "computed"
    cache_read_performed = False
    response_computed = False
    try:
        if cache_entry is not None and cache_entry["cache_path"] is not None:
            _verbose_step(config, record, "Loading response cache")
            started = time.perf_counter()
            bundle = _load_train_cache(
                cache_entry["cache_path"], record, config_signature
            )
            metrics["cache_read_seconds"] += time.perf_counter() - started
            cache_read_performed = True
        else:
            _verbose_step(config, record, "Loading inputs and computing responses")
            bundle, timing = _compute_raw_bundle(record, config)
            response_computed = True
            for key, value in timing.items():
                metrics[key] += value

        stage = "normalization"
        started = time.perf_counter()
        normalized = {
            key: _normalize_response(
                bundle["responses"][key], bundle["analysis_mask"],
                normalization["responses"][key], normalization["epsilon"],
            )
            for key in RESPONSE_KEYS
        }
        metrics["normalization_seconds"] += time.perf_counter() - started

        stage = "fusion"
        started = time.perf_counter()
        fused_raw = _fuse_responses(
            normalized, bundle["analysis_mask"], config["fusion"]
        )
        fusion_seconds = time.perf_counter() - started

        stage = "artifact_removal_and_denoising"
        started = time.perf_counter()
        artifact_mask, artifact_stats = _reconstruct_artifacts(
            fused_raw, bundle["inner_mask"], config["artifact_removal"],
            normalization["epsilon"],
        )
        valid_response_mask = bundle["inner_mask"] & (~artifact_mask)
        hysteresis_mask, high_seed, low_support = _evidence_hysteresis(
            fused_raw, valid_response_mask, config["segmentation"]
        )
        final_defect_mask, component_before, component_after = (
            _component_quality_filter(
                hysteresis_mask, bundle["responses"]["base"],
                config["component_quality"],
            )
        )
        final_defect_mask &= valid_response_mask
        clean_response = bundle["responses"]["base"].copy()
        clean_response[~final_defect_mask] = 0.0
        clean_response[artifact_mask] = 0.0
        clean_response[~bundle["inner_mask"]] = 0.0
        residual_png = np.clip(
            np.rint(clean_response), 0, 255
        ).astype(np.uint8)
        residual_png[~final_defect_mask] = 0
        residual_png[artifact_mask] = 0
        residual_png[~bundle["inner_mask"]] = 0
        artifact_seconds = time.perf_counter() - started
        expected_shape = (record["source_height"], record["source_width"])
        if residual_png.shape != expected_shape:
            raise ValueError("Output response dimensions changed")
        if np.any(residual_png[~bundle["inner_mask"]]):
            raise ValueError("Final residual response is nonzero outside the lens inner mask")

        stage = "saving_result"
        started = time.perf_counter()
        compression = config["outputs"]["png_compression"]
        _save_png(output_path, residual_png, compression)
        diagnostic_config = config["diagnostic_outputs"]
        if bool(diagnostic_config["enabled"]):
            if bool(diagnostic_config["save_estimated_background"]):
                _save_png(
                    diagnostic_paths["estimated_background"],
                    bundle["diagnostics"]["estimated_background"],
                    compression,
                )
            if bool(diagnostic_config["save_raw_residual_response"]):
                _save_png(
                    diagnostic_paths["raw_residual_response"],
                    bundle["diagnostics"]["raw_residual_response"],
                    compression,
                )
        save_seconds = time.perf_counter() - started
        height, width = residual_png.shape
        index.update(
            source_width=record["source_width"], source_height=record["source_height"],
            output_width=width, output_height=height,
            processing_status="success", error_message="",
        )
        summary.update(
            source_width=record["source_width"], source_height=record["source_height"],
            output_width=width, output_height=height,
            diameter=round_value(bundle["diameter"]),
            diameter_method=bundle["diameter_method"],
            analysis_geometry_method=bundle["analysis_geometry_method"],
            analysis_pixel_count=int(np.count_nonzero(bundle["analysis_mask"])),
            gaussian_sigma=round_value(bundle["gaussian_sigma"]),
            gaussian_kernel_size=bundle["gaussian_kernel_size"],
            texture_window_size=bundle["texture_window_size"],
            artifact_pixel_count=artifact_stats["artifact_pixel_count"],
            rim_artifact_pixel_count=artifact_stats["rim_artifact_pixel_count"],
            fixture_artifact_pixel_count=artifact_stats["fixture_artifact_pixel_count"],
            valid_response_pixel_count=int(np.count_nonzero(valid_response_mask)),
            high_seed_pixel_count=int(np.count_nonzero(high_seed)),
            low_support_pixel_count=int(np.count_nonzero(low_support)),
            hysteresis_pixel_count=int(np.count_nonzero(hysteresis_mask)),
            component_count_before_quality=component_before,
            component_count_after_quality=component_after,
            final_defect_pixel_count=int(np.count_nonzero(final_defect_mask)),
            response_nonzero_pixel_count=int(np.count_nonzero(residual_png)),
            response_max=int(residual_png.max()), failure_stage="",
            processing_status="success", error_message="",
        )
    except Exception as exc:
        fusion_seconds = locals().get("fusion_seconds", 0.0)
        artifact_seconds = locals().get("artifact_seconds", 0.0)
        save_seconds = locals().get("save_seconds", 0.0)
        message = "{}: {}".format(type(exc).__name__, exc)
        index.update(processing_status="error", error_message=message)
        summary.update(processing_status="error", error_message=message, failure_stage=stage)
        warning = "image_id={} stage={} error={}".format(record["image_id"], stage, message)
        warnings.append(warning)
        LOGGER.warning(warning)

    response_compute_seconds = metrics["gaussian_seconds"] + metrics["raw_response_seconds"]
    total_seconds = (
        metrics["input_load_seconds"] + response_compute_seconds
        + metrics["cache_write_seconds"] + metrics["cache_read_seconds"]
        + metrics["normalization_seconds"] + fusion_seconds
        + artifact_seconds + save_seconds
    )
    total_seconds = max(total_seconds, time.perf_counter() - final_started)
    slow = total_seconds > float(config["performance_warning"]["slow_image_seconds"])
    if slow:
        warning = "image_id={} stage=performance warning=slow_image total_seconds={:.3f}".format(
            record["image_id"], total_seconds
        )
        warnings.append(warning)
        LOGGER.warning(warning)
    summary.update(
        load_seconds=round(metrics["input_load_seconds"], 6),
        gaussian_seconds=round(metrics["gaussian_seconds"], 6),
        response_seconds=round(
            metrics["raw_response_seconds"] + metrics["normalization_seconds"]
            + fusion_seconds, 6
        ),
        input_load_seconds=round(metrics["input_load_seconds"], 6),
        response_compute_seconds=round(response_compute_seconds, 6),
        cache_write_seconds=round(metrics["cache_write_seconds"], 6),
        cache_read_seconds=round(metrics["cache_read_seconds"], 6),
        normalization_seconds=round(metrics["normalization_seconds"], 6),
        fusion_seconds=round(fusion_seconds, 6),
        artifact_seconds=round(artifact_seconds, 6),
        save_seconds=round(save_seconds, 6),
        total_seconds=round(total_seconds, 6),
        response_source=response_source,
        cache_reused=bool(metrics["cache_reused"]),
        slow_image_warning=slow,
    )
    return {
        "index": index,
        "summary": summary,
        "warnings": warnings,
        "cache_read_performed": cache_read_performed,
        "response_computed": response_computed,
    }


def _cache_size(cache_dir):
    if cache_dir is None or not Path(cache_dir).exists():
        return 0
    return sum(
        path.stat().st_size for path in Path(cache_dir).rglob("*") if path.is_file()
    )


def _remove_cache(cache_dir):
    if cache_dir is None or not Path(cache_dir).exists():
        return False
    root = Path(cache_dir).parent
    shutil.rmtree(root)
    return True


def _log_startup_summary(config_path, stage1_dir, output_dir, records_by_split, config):
    total = sum(len(records) for records in records_by_split.values())
    LOGGER.info("Stage 2 config: %s", config_path)
    LOGGER.info("Stage 1 input: %s", stage1_dir)
    LOGGER.info("Stage 2 output: %s", output_dir)
    for split in config["dataset"]["output_splits"]:
        LOGGER.info("%s images: %d", str(split).capitalize(), len(records_by_split[str(split)]))
    LOGGER.info("Total images: %d", total)
    LOGGER.info("Train normalization required: yes (cache build plus histogram pass)")
    LOGGER.info("Overwrite: %s", bool(config["outputs"].get("overwrite", False)))


def run_stage2(config_path):
    total_started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    step = _announce_start("Loading configuration...")
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    _require_progress_dependency(config)
    _configure_opencv(config)
    if not bool(config["performance"]["cache_train_responses"]):
        raise ValueError(
            "performance.cache_train_responses must be true so each train "
            "response is computed only once"
        )
    config_signature = _cache_config_signature(config)
    config_dir = config_path.parent
    _announce_done("Loading configuration", step)

    step = _announce_start("Reading Stage 1 index...")
    stage1_dir = configured_path(config["paths"]["stage1_output_dir"], config_dir)
    if not stage1_dir.exists():
        raise FileNotFoundError("Stage 1 input directory not found: {}".format(stage1_dir))
    stage1_index = stage1_dir / str(config["input"]["geometry_index_filename"])
    if not stage1_index.exists():
        raise FileNotFoundError("Stage 1 geometry index not found: {}".format(stage1_index))
    rows = _read_stage1_rows(stage1_index, config)
    _announce_done("Reading Stage 1 index", step)

    step = _announce_start("Validating input paths...")
    warnings = []
    records, records_by_id = _deduplicate_records(rows, stage1_dir, config, warnings)
    split_order = [str(value) for value in config["dataset"]["output_splits"]]
    records.sort(key=lambda item: (
        split_order.index(item["split"]), item["image_id"]
    ))
    if len(records_by_id) != len(records):
        raise ValueError("Internal image_id index mismatch")
    records_by_split = _build_split_index(records, split_order)
    train_records = records_by_split["train"]
    if not train_records:
        raise ValueError("No train records are available for global normalization")
    output_candidate = configured_path(config["paths"]["output_dir"], config_dir)
    _validate_path_scope(output_candidate, stage1_dir, records, config, config_dir)
    _announce_done("Validating input paths", step)

    step = _announce_start("Preparing Stage 2 output...")
    output_dir = _prepare_output(config, config_dir)
    _log_startup_summary(config_path, stage1_dir, output_dir, records_by_split, config)
    _announce_done("Preparing Stage 2 output", step)

    step = _announce_start("Building train cache...")
    cache_state = _build_train_response_cache(
        train_records, output_dir, config, config_signature, warnings
    )
    train_cache_build_seconds = cache_state["elapsed_seconds"]
    _announce_done("Building train cache", step)

    step = _announce_start("Computing train histograms...")
    histogram_state = _normalization_histogram_pass(
        train_records, cache_state, config, config_signature, warnings
    )
    normalization = histogram_state["normalization"]
    _validate_normalization_parameters(normalization)
    train_histogram_seconds = histogram_state["elapsed_seconds"]
    normalization["response_range_pass_seconds"] = round(train_cache_build_seconds, 6)
    normalization["histogram_pass_seconds"] = round(train_histogram_seconds, 6)
    normalization_path = output_dir / str(
        config["outputs"]["normalization_parameters_json"]
    )
    with normalization_path.open("w", encoding="utf-8") as handle:
        json.dump(normalization, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    _announce_done("Computing train histograms", step)

    step = _announce_start("Processing train/val/test...")
    index_rows, summary_rows = [], []
    residual_dir_name = str(config["outputs"]["clean_residual_response_dir"])
    processing_seconds_by_split = {}
    counters = {
        "train_response_compute_count": (
            cache_state["response_compute_count"]
            + histogram_state["response_compute_count"]
        ),
        "train_cache_read_count": (
            cache_state["cache_read_count"] + histogram_state["cache_read_count"]
        ),
        "val_response_compute_count": 0,
        "test_response_compute_count": 0,
    }
    processed_number = 0
    for split in split_order:
        split_records = records_by_split[split]
        split_started = time.perf_counter()
        success = errors = 0
        bar = _progress(
            len(split_records),
            "Stage 2 [3/3] Generate clean response: {}".format(split),
            config,
        )
        try:
            for record in split_records:
                output_path = (
                    output_dir / split / residual_dir_name
                    / "{}.png".format(record["artifact_id"])
                )
                diagnostic_config = config["diagnostic_outputs"]
                diagnostics_enabled = bool(diagnostic_config["enabled"])
                diagnostic_paths = {}
                if (
                    diagnostics_enabled
                    and bool(diagnostic_config["save_estimated_background"])
                ):
                    diagnostic_paths["estimated_background"] = (
                        output_dir / split
                        / str(diagnostic_config["estimated_background_dir"])
                        / "{}.png".format(record["artifact_id"])
                    )
                if (
                    diagnostics_enabled
                    and bool(diagnostic_config["save_raw_residual_response"])
                ):
                    diagnostic_paths["raw_residual_response"] = (
                        output_dir / split
                        / str(diagnostic_config["raw_residual_response_dir"])
                        / "{}.png".format(record["artifact_id"])
                    )
                cache_entry = (
                    cache_state["entries"].get(record["image_id"])
                    if split == "train" else None
                )
                result = _process_record(
                    record, output_path, diagnostic_paths, normalization,
                    config, config_signature, cache_entry,
                )
                index_rows.append(result["index"])
                summary_rows.append(result["summary"])
                warnings.extend(result["warnings"])
                if result["index"]["processing_status"] == "success":
                    success += 1
                else:
                    errors += 1
                if split == "train" and result["cache_read_performed"]:
                    counters["train_cache_read_count"] += 1
                if split in ("val", "test") and result["response_computed"]:
                    counters["{}_response_compute_count".format(split)] += 1
                processed_number += 1
                _progress_update(bar, record, success, errors, len(warnings), config)
                _maybe_collect(processed_number, config)
        finally:
            _close_progress(bar)
        processing_seconds_by_split[split] = time.perf_counter() - split_started
    _announce_done("Processing train/val/test", step)

    write_csv(
        output_dir / str(config["outputs"]["stage2_image_index_csv"]),
        index_rows, INDEX_FIELDS,
    )

    status_counts = dict(sorted(Counter(
        str(row["processing_status"]) for row in index_rows
    ).items()))
    overall_success = (
        len(index_rows) == len(records)
        and status_counts.get("success", 0) == len(records)
    )
    cache_size_bytes = _cache_size(cache_state["cache_dir"])
    cache_removed_after_success = False
    try:
        if overall_success and bool(config["performance"]["remove_cache_after_success"]):
            cache_removed_after_success = _remove_cache(cache_state["cache_dir"])
        elif (
            not overall_success
            and not bool(config["performance"]["keep_cache_on_failure"])
        ):
            _remove_cache(cache_state["cache_dir"])
    except Exception as exc:
        message = "Cache cleanup failed: {}".format(exc)
        warnings.append(message)
        LOGGER.warning(message)

    warning_path = output_dir / str(config["outputs"]["warning_log"])
    warning_path.write_text(
        ("\n".join(warnings) + "\n") if warnings else "", encoding="utf-8"
    )
    durations = [float(row["total_seconds"]) for row in summary_rows]
    slow_image_count = sum(bool(row["slow_image_warning"]) for row in summary_rows)
    slowest_row = max(summary_rows, key=lambda row: float(row["total_seconds"])) if summary_rows else None
    total_elapsed = time.perf_counter() - total_started
    summary = {
        "stage": "stage2_defect_response",
        "coordinate_mode": "source_full_frame",
        "stage1_geometry_index": str(stage1_index),
        "output_dir": str(output_dir),
        "normalization_parameters": str(normalization_path),
        "normalization_source_split": "train",
        "output_splits": split_order,
        "image_count": len(index_rows),
        "processing_status_counts": status_counts,
        "warning_count": len(warnings),
        "total_elapsed_seconds": round(total_elapsed, 6),
        "train_cache_build_seconds": round(train_cache_build_seconds, 6),
        "train_histogram_seconds": round(train_histogram_seconds, 6),
        "train_output_seconds": round(processing_seconds_by_split.get("train", 0.0), 6),
        "val_output_seconds": round(processing_seconds_by_split.get("val", 0.0), 6),
        "test_output_seconds": round(processing_seconds_by_split.get("test", 0.0), 6),
        "train_response_compute_count": counters["train_response_compute_count"],
        "train_cache_read_count": counters["train_cache_read_count"],
        "val_response_compute_count": counters["val_response_compute_count"],
        "test_response_compute_count": counters["test_response_compute_count"],
        "cache_size_bytes": int(cache_size_bytes),
        "cache_removed_after_success": cache_removed_after_success,
        "average_seconds_per_image": round(sum(durations) / len(durations), 6)
        if durations else 0.0,
        "maximum_seconds_per_image": round(max(durations), 6) if durations else 0.0,
        "slowest_image_id": slowest_row["image_id"] if slowest_row else "",
        "slow_image_count": slow_image_count,
        "processing_seconds_by_split": {
            key: round(value, 6) for key, value in processing_seconds_by_split.items()
        },
        "saved_image_per_input": "clean_residual_response_png_only",
        "labels_modified": False,
        "crop_applied": False,
        "resize_applied": False,
        "directional_response_enabled": False,
        "dark_response_enabled": False,
        "iterative_reconstruction_enabled": False,
    }
    summary_path = output_dir / str(config["outputs"]["summary_json"])
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("Stage 2 summary:", flush=True)
    print("  Processed images: {}".format(len(index_rows)), flush=True)
    print("  Success: {}".format(status_counts.get("success", 0)), flush=True)
    print("  Failed: {}".format(status_counts.get("error", 0)), flush=True)
    print(
        "  Train response computations: {}".format(
            counters["train_response_compute_count"]
        ), flush=True,
    )
    print("  Train cache reads: {}".format(counters["train_cache_read_count"]), flush=True)
    print("  Total elapsed: {:.2f}s".format(total_elapsed), flush=True)
    print(
        "  Average per image: {:.2f}s".format(
            summary["average_seconds_per_image"]
        ), flush=True,
    )
    if slowest_row is not None:
        print(
            "  Slowest image: {} ({:.2f}s)".format(
                slowest_row["image_id"], float(slowest_row["total_seconds"])
            ), flush=True,
        )
    LOGGER.info("Stage 2 clean defect response complete: %s", output_dir)
    return summary
