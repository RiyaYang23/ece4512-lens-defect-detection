"""Generate the final k5-i1, k5-i2, and k5-i3 variants from Stage 2 output.

The Stage 2 clean response is the primary algorithm input.  The original image
and inner lens mask referenced by the Stage 2 index are read-only auxiliaries
used for the same LAB-luminance fusion performed by the established pipeline.
Only final fused images are saved; every mask and response remains in memory.
"""

import csv
import gc
import json
import logging
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from geometry_dataset_utils import configured_path, load_yaml

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


LOGGER = logging.getLogger("lens_defect.stage3_morphology_grid")
REQUIRED_GRID = tuple((5, iterations) for iterations in (1, 2, 3))


def _group_name(kernel_size, iterations):
    return "k{}_i{}".format(int(kernel_size), int(iterations))


def _path_is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _validate_configuration(config):
    raw_grid = config["dilation"]["combinations"]
    if not isinstance(raw_grid, list):
        raise ValueError("dilation.combinations must be a list")
    combinations = []
    for item in raw_grid:
        if not isinstance(item, dict):
            raise ValueError("Each dilation combination must be a mapping")
        kernel_size = int(item["kernel_size"])
        iterations = int(item["iterations"])
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("Dilation kernel sizes must be positive odd integers")
        if iterations <= 0:
            raise ValueError("Dilation iterations must be positive integers")
        combinations.append((kernel_size, iterations))
    if len(combinations) != 3 or set(combinations) != set(REQUIRED_GRID):
        raise ValueError(
            "Stage 3 must contain exactly k5 x iterations 1/2/3"
        )
    if len(combinations) != len(set(combinations)):
        raise ValueError("Dilation combinations must be unique")

    kernel_shape = str(config["dilation"]["kernel_shape"]).lower()
    if kernel_shape != "ellipse":
        raise ValueError("dilation.kernel_shape must remain ellipse")

    segmentation = config["segmentation"]
    if str(segmentation["method"]).lower() != "hysteresis":
        raise ValueError("segmentation.method must remain hysteresis")
    low = float(segmentation["low_threshold"])
    high = float(segmentation["high_threshold"])
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("Segmentation thresholds must satisfy 0 <= low <= high <= 1")
    if int(segmentation["connectivity"]) not in (4, 8):
        raise ValueError("segmentation.connectivity must be 4 or 8")

    if str(config["fusion"]["color_mode"]).lower() != "lab_luminance":
        raise ValueError("fusion.color_mode must remain lab_luminance")
    if float(config["fusion"]["alpha"]) < 0.0:
        raise ValueError("fusion.alpha must be nonnegative")

    input_splits = [str(item) for item in config["dataset"]["input_splits"]]
    output_splits = [str(item) for item in config["dataset"]["output_splits"]]
    mapping = {
        str(key): str(value)
        for key, value in config["dataset"]["split_mapping"].items()
    }
    if set(mapping) != set(input_splits):
        raise ValueError("dataset.split_mapping must define every input split")
    if set(mapping.values()) != set(output_splits):
        raise ValueError("dataset.split_mapping must produce every output split")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("dataset.split_mapping must be one-to-one")

    extension = str(config["input"]["required_image_extension"]).lower()
    if extension != ".png":
        raise ValueError("Stage 2 final image format is expected to be .png")
    return combinations, input_splits, output_splits, mapping


def _configure_runtime(config):
    cv2.setUseOptimized(True)
    threads = config["performance"].get("opencv_threads")
    if threads is not None:
        threads = int(threads)
        if threads <= 0:
            raise ValueError("performance.opencv_threads must be null or positive")
        cv2.setNumThreads(threads)
    if bool(config["progress"]["enabled"]) and tqdm is None:
        raise RuntimeError(
            "progress.enabled is true but tqdm is unavailable in the active environment"
        )


def _read_stage2_rows(index_path, config):
    columns = config["input"]["columns"]
    required_columns = {str(value) for value in columns.values()}
    with Path(index_path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Stage 2 index is missing columns: {}".format(sorted(missing))
            )
        rows = list(reader)
    if not rows:
        raise ValueError("Stage 2 index is empty: {}".format(index_path))
    return rows


def _index_path(raw_value, stage2_dir):
    path = Path(str(raw_value)).expanduser()
    if not path.is_absolute():
        path = Path(stage2_dir) / path
    return path.resolve()


def _safe_artifact(value):
    artifact = str(value).strip()
    if not artifact or Path(artifact).name != artifact or artifact in (".", ".."):
        raise ValueError("Unsafe artifact_id: {}".format(value))
    return artifact


def _record_from_row(row, row_number, stage2_dir, config, split_mapping):
    columns = config["input"]["columns"]
    status = str(row[columns["processing_status"]])
    if status != str(config["input"]["required_status"]):
        raise ValueError("processing_status is {}".format(status))
    mode = str(row[columns["coordinate_mode"]])
    if mode != str(config["input"]["required_coordinate_mode"]):
        raise ValueError("coordinate_mode is {}".format(mode))

    input_split = str(row[columns["split"]])
    if input_split not in split_mapping:
        raise ValueError("Unsupported Stage 2 split: {}".format(input_split))
    artifact = _safe_artifact(row[columns["artifact_id"]])
    width = int(row[columns["output_width"]])
    height = int(row[columns["output_height"]])
    source_width = int(row[columns["source_width"]])
    source_height = int(row[columns["source_height"]])
    if width <= 0 or height <= 0:
        raise ValueError("Stage 2 dimensions must be positive")
    if (width, height) != (source_width, source_height):
        raise ValueError("Stage 2 output is not full-frame")

    clean_path = _index_path(
        row[columns["clean_residual_response_path"]], stage2_dir
    )
    original_path = _index_path(row[columns["original_image_path"]], stage2_dir)
    inner_mask_path = _index_path(row[columns["inner_mask_path"]], stage2_dir)
    for description, path in (
        ("Stage 2 final image", clean_path),
        ("original image", original_path),
        ("inner mask", inner_mask_path),
    ):
        if not path.is_file():
            raise FileNotFoundError("{} not found: {}".format(description, path))

    required_extension = str(config["input"]["required_image_extension"]).lower()
    final_directory = str(config["input"]["final_image_directory_name"])
    if not _path_is_within(clean_path, stage2_dir):
        raise ValueError("Stage 2 final image path is outside Stage 2 output")
    if clean_path.parent.name != final_directory:
        raise ValueError(
            "Stage 2 final image is not inside {}: {}".format(
                final_directory, clean_path
            )
        )
    if clean_path.parent.parent.name != input_split:
        raise ValueError("Stage 2 final image split path disagrees with its index row")
    if clean_path.suffix.lower() != required_extension:
        raise ValueError(
            "Stage 2 final image has unexpected format: {}".format(clean_path)
        )
    if clean_path.stem != artifact:
        raise ValueError(
            "Stage 2 filename does not match artifact_id: {}".format(clean_path)
        )
    return {
        "row_number": int(row_number),
        "image_id": str(row[columns["image_id"]]),
        "artifact_id": artifact,
        "input_split": input_split,
        "output_split": split_mapping[input_split],
        "clean_path": clean_path,
        "original_path": original_path,
        "inner_mask_path": inner_mask_path,
        "filename": clean_path.name,
        "width": width,
        "height": height,
    }


def _build_records(rows, stage2_dir, config, split_mapping):
    records = []
    invalid = []
    image_ids = set()
    artifacts = set()
    for row_number, row in enumerate(rows, start=2):
        try:
            record = _record_from_row(
                row, row_number, stage2_dir, config, split_mapping
            )
            if record["image_id"] in image_ids:
                raise ValueError("Duplicate image_id: {}".format(record["image_id"]))
            artifact_key = (record["output_split"], record["filename"].casefold())
            if artifact_key in artifacts:
                raise ValueError(
                    "Duplicate output filename: {}/{}".format(*artifact_key)
                )
            image_ids.add(record["image_id"])
            artifacts.add(artifact_key)
            records.append(record)
        except Exception as exc:
            input_split = str(row.get(config["input"]["columns"]["split"], ""))
            invalid.append(
                {
                    "row_number": row_number,
                    "image_id": str(
                        row.get(config["input"]["columns"]["image_id"], "")
                    ),
                    "output_split": split_mapping.get(input_split),
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            )
    return records, invalid


def _decode(path, mode, description):
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, mode)
    if image is None:
        raise ValueError("Cannot read {}: {}".format(description, path))
    return image


def _load_inputs(record):
    response = _decode(
        record["clean_path"], cv2.IMREAD_GRAYSCALE, "Stage 2 final image"
    )
    original = _decode(record["original_path"], cv2.IMREAD_COLOR, "original image")
    inner_image = _decode(
        record["inner_mask_path"], cv2.IMREAD_GRAYSCALE, "inner mask"
    )
    expected_shape = (record["height"], record["width"])
    if response.ndim != 2 or inner_image.ndim != 2:
        raise ValueError("Stage 2 image and inner mask must be single-channel")
    if response.shape != expected_shape:
        raise ValueError(
            "Stage 2 decoded size {} does not match index {}".format(
                response.shape, expected_shape
            )
        )
    if original.shape[:2] != expected_shape or inner_image.shape != expected_shape:
        raise ValueError("Original, Stage 2, and inner mask dimensions differ")
    inner_mask = inner_image > 0
    if not np.any(inner_mask):
        raise ValueError("Inner mask is empty")
    response = np.ascontiguousarray(response, dtype=np.uint8)
    if np.any(response[~inner_mask]):
        raise ValueError("Stage 2 final image is nonzero outside inner mask")
    return original, response, inner_mask


def _connected_hysteresis(response, inner_mask, segmentation):
    low_threshold = float(segmentation["low_threshold"])
    high_threshold = float(segmentation["high_threshold"])
    connectivity = int(segmentation["connectivity"])
    scaled = response.astype(np.float32) / 255.0
    weak = inner_mask & (scaled >= low_threshold)
    strong = inner_mask & (scaled >= high_threshold)
    if not np.any(weak) or not np.any(strong):
        return np.zeros(response.shape, dtype=bool)
    component_count, labels = cv2.connectedComponents(
        weak.astype(np.uint8), connectivity=connectivity
    )
    if component_count <= 1:
        return np.zeros(response.shape, dtype=bool)
    selected_labels = np.unique(labels[strong])
    selected_labels = selected_labels[selected_labels != 0]
    if selected_labels.size == 0:
        return np.zeros(response.shape, dtype=bool)
    selected = np.zeros(component_count, dtype=bool)
    selected[selected_labels] = True
    return selected[labels]


def _prepare_common_processing(record, config):
    original, response, inner_mask = _load_inputs(record)
    seed_mask = _connected_hysteresis(
        response, inner_mask, config["segmentation"]
    )
    seed_response = np.zeros(response.shape, dtype=np.uint8)
    seed_response[seed_mask] = response[seed_mask]
    lab_image = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
    luminance = lab_image[:, :, 0].astype(np.float32)
    return original, response, inner_mask, seed_mask, seed_response, lab_image, luminance


def _create_variant(common, kernel_size, iterations, config):
    original, response, inner_mask, seed_mask, seed_response, lab_image, luminance = common
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(kernel_size), int(kernel_size))
    )
    expanded_mask = cv2.dilate(
        seed_mask.astype(np.uint8), kernel, iterations=int(iterations)
    ) > 0
    expanded_mask &= inner_mask
    expanded_response = cv2.dilate(
        seed_response, kernel, iterations=int(iterations)
    )
    expanded_response[~expanded_mask] = 0
    expanded_response[~inner_mask] = 0

    alpha = float(config["fusion"]["alpha"])
    boosted_luminance = np.clip(
        luminance + alpha * expanded_response.astype(np.float32), 0.0, 255.0
    )
    modified_lab = lab_image.copy()
    modified_luminance = modified_lab[:, :, 0]
    modified_luminance[expanded_mask] = np.rint(
        boosted_luminance[expanded_mask]
    ).astype(np.uint8)
    converted = cv2.cvtColor(modified_lab, cv2.COLOR_LAB2BGR)
    result = original.copy()
    result[expanded_mask] = converted[expanded_mask]
    if result.shape != original.shape or result.shape[:2] != response.shape:
        raise ValueError("Stage 3 result changed image dimensions")
    if result.dtype != np.uint8:
        raise ValueError("Stage 3 result must remain uint8")
    return result


def _write_png(path, image, compression):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(
        ".png", image, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
    )
    if not success:
        raise IOError("PNG encoding failed: {}".format(path))
    temporary = path.with_name(path.name + ".writing")
    try:
        encoded.tofile(str(temporary))
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _check_output_image(path, record):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Output image not found: {}".format(path))
    if path.suffix.lower() != ".png":
        raise ValueError("Output format changed: {}".format(path))
    image = _decode(path, cv2.IMREAD_COLOR, "Stage 3 output")
    expected = (record["height"], record["width"])
    if image.shape[:2] != expected:
        raise ValueError(
            "Output size {} does not match Stage 2 input {}: {}".format(
                image.shape[:2], expected, path
            )
        )
    return image


def _output_path(output_dir, group, record, config):
    image_dir = str(config["outputs"]["image_directory_name"])
    return (
        Path(output_dir)
        / group
        / record["output_split"]
        / image_dir
        / record["filename"]
    )


def _empty_split_statistics(output_splits):
    return {
        split: {"total": 0, "success": 0, "skipped": 0, "failed": 0}
        for split in output_splits
    }


def _new_group_statistics(combinations, output_dir, output_splits, total):
    statistics = {}
    for kernel_size, iterations in combinations:
        group = _group_name(kernel_size, iterations)
        statistics[group] = {
            "kernel_size": kernel_size,
            "iterations": iterations,
            "output_dir": str(Path(output_dir) / group),
            "total": int(total),
            "success": 0,
            "skipped": 0,
            "failed": 0,
            "by_split": _empty_split_statistics(output_splits),
            "failures": [],
        }
    return statistics


def _record_failure(statistics, group, record, message):
    statistics[group]["failed"] += 1
    output_split = record.get("output_split")
    if output_split in statistics[group]["by_split"]:
        statistics[group]["by_split"][output_split]["failed"] += 1
    statistics[group]["failures"].append(
        {
            "image_id": record.get("image_id", ""),
            "row_number": record.get("row_number"),
            "error": str(message),
        }
    )


def _record_result(statistics, group, record, result):
    statistics[group][result] += 1
    statistics[group]["by_split"][record["output_split"]][result] += 1


def _progress_bar(total, config):
    if tqdm is None:
        return None
    return tqdm(
        total=int(total),
        desc="Stage 3 morphology grid",
        unit="image",
        disable=not bool(config["progress"]["enabled"]),
        leave=bool(config["progress"]["leave_bar"]),
        dynamic_ncols=True,
    )


def _verify_group(group, records, input_total, output_dir, output_splits, config):
    image_dir_name = str(config["outputs"]["image_directory_name"])
    expected_names = {split: set() for split in output_splits}
    valid_count = 0
    problems = []
    for record in records:
        expected_names[record["output_split"]].add(record["filename"])
        path = _output_path(output_dir, group, record, config)
        try:
            _check_output_image(path, record)
            valid_count += 1
        except Exception as exc:
            problems.append(
                {
                    "image_id": record["image_id"],
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            )

    actual_count = 0
    extra_files = []
    count_by_split = {}
    for split in output_splits:
        image_dir = Path(output_dir) / group / split / image_dir_name
        all_files = (
            [path for path in image_dir.iterdir() if path.is_file()]
            if image_dir.is_dir() else []
        )
        files = [path for path in all_files if path.suffix.lower() == ".png"]
        unexpected_formats = [
            str(path) for path in all_files if path.suffix.lower() != ".png"
        ]
        count_by_split[split] = len(all_files)
        actual_count += len(all_files)
        extra_files.extend(
            str(path)
            for path in files
            if path.name not in expected_names[split]
        )
        extra_files.extend(unexpected_formats)
    count_matches = (
        actual_count == int(input_total)
        and valid_count == int(input_total)
        and not extra_files
        and not problems
    )
    return {
        "expected_count": int(input_total),
        "filesystem_count": actual_count,
        "readable_size_valid_count": valid_count,
        "count_by_split": count_by_split,
        "extra_files": extra_files,
        "verification_failures": problems,
        "count_matches_stage2": bool(count_matches),
    }


def _write_summary(output_dir, summary):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / "stage3_batch_summary_{}.json".format(timestamp)
    counter = 1
    while path.exists():
        path = Path(output_dir) / "stage3_batch_summary_{}_{}.json".format(
            timestamp, counter
        )
        counter += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    summary["summary_path"] = str(path)
    temporary = path.with_name(path.name + ".writing")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def run_stage3_morphology_grid(config_path, overwrite=False):
    """Run every configured Stage 3 variant and return the final report."""
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    combinations, input_splits, output_splits, split_mapping = (
        _validate_configuration(config)
    )
    _configure_runtime(config)
    config_dir = config_path.parent
    project_root = configured_path(config["paths"]["project_root"], config_dir)
    stage2_dir = configured_path(config["paths"]["stage2_output_dir"], config_dir)
    output_dir = configured_path(config["paths"]["output_dir"], config_dir)
    required_output = (project_root / "data" / "yolo_inputs").resolve()
    if output_dir != required_output:
        raise ValueError(
            "Stage 3 output must be exactly {} (configured: {})".format(
                required_output, output_dir
            )
        )
    if not _path_is_within(stage2_dir, project_root):
        raise ValueError("Stage 2 input is outside the current lens_defect project")
    if not _path_is_within(output_dir, project_root):
        raise ValueError("Stage 3 output is outside the current lens_defect project")
    if output_dir == stage2_dir or _path_is_within(output_dir, stage2_dir):
        raise ValueError("Stage 3 output overlaps Stage 2 input")
    if not stage2_dir.is_dir():
        raise FileNotFoundError("Stage 2 output directory not found: {}".format(stage2_dir))

    index_path = stage2_dir / str(config["input"]["stage2_index_filename"])
    summary_path = stage2_dir / str(config["input"]["stage2_summary_filename"])
    if not index_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            "Stage 2 index or summary is missing: {}, {}".format(
                index_path, summary_path
            )
        )
    with summary_path.open("r", encoding="utf-8") as handle:
        stage2_summary = json.load(handle)
    if stage2_summary.get("stage") != "stage2_defect_response":
        raise RuntimeError("Unexpected Stage 2 summary stage name")
    if stage2_summary.get("coordinate_mode") != "source_full_frame":
        raise RuntimeError("Stage 2 summary is not source_full_frame")
    if [str(item) for item in stage2_summary.get("output_splits", [])] != input_splits:
        raise RuntimeError("Stage 2 summary split order differs from the configuration")
    rows = _read_stage2_rows(index_path, config)
    expected_counts = {
        str(key): int(value)
        for key, value in config["dataset"]["expected_input_counts"].items()
    }
    actual_counts = dict(Counter(
        str(row[config["input"]["columns"]["split"]]) for row in rows
    ))
    if actual_counts != expected_counts:
        raise RuntimeError(
            "Stage 2 split counts differ from the configured dataset: actual={}, expected={}".format(
                actual_counts, expected_counts
            )
        )
    if int(stage2_summary.get("image_count", 0)) != len(rows):
        raise RuntimeError("Stage 2 summary and index image counts differ")
    if stage2_summary.get("processing_status_counts") != {"success": len(rows)}:
        raise RuntimeError("Stage 2 summary is not fully successful")

    records, invalid_records = _build_records(
        rows, stage2_dir, config, split_mapping
    )
    statistics = _new_group_statistics(
        combinations, output_dir, output_splits, len(rows)
    )
    for group in statistics:
        for invalid in invalid_records:
            _record_failure(statistics, group, invalid, invalid["error"])
    for record in records:
        for group in statistics:
            statistics[group]["by_split"][record["output_split"]]["total"] += 1
    for invalid in invalid_records:
        if invalid.get("output_split") in output_splits:
            for group in statistics:
                statistics[group]["by_split"][invalid["output_split"]]["total"] += 1

    LOGGER.info("Stage 2 final input: %s", stage2_dir)
    LOGGER.info("Stage 2 indexed images: %d", len(rows))
    LOGGER.info("Stage 3 output: %s", output_dir)
    LOGGER.info("Overwrite existing images: %s", bool(overwrite))
    bar = _progress_bar(len(records), config)
    try:
        for record_number, record in enumerate(records, start=1):
            pending = []
            for kernel_size, iterations in combinations:
                group = _group_name(kernel_size, iterations)
                destination = _output_path(output_dir, group, record, config)
                if destination.exists() and not overwrite:
                    try:
                        _check_output_image(destination, record)
                        _record_result(statistics, group, record, "skipped")
                    except Exception as exc:
                        _record_failure(
                            statistics,
                            group,
                            record,
                            "Existing output is invalid; rerun with --overwrite: {}: {}".format(
                                type(exc).__name__, exc
                            ),
                        )
                else:
                    pending.append((kernel_size, iterations, group, destination))

            if pending:
                try:
                    common = _prepare_common_processing(record, config)
                except Exception as exc:
                    message = "Input/segmentation failure: {}: {}".format(
                        type(exc).__name__, exc
                    )
                    for _, _, group, _ in pending:
                        _record_failure(statistics, group, record, message)
                    common = None
                if common is not None:
                    for kernel_size, iterations, group, destination in pending:
                        try:
                            final_image = _create_variant(
                                common, kernel_size, iterations, config
                            )
                            _write_png(
                                destination,
                                final_image,
                                config["outputs"]["png_compression"],
                            )
                            _check_output_image(destination, record)
                            _record_result(statistics, group, record, "success")
                        except Exception as exc:
                            _record_failure(
                                statistics,
                                group,
                                record,
                                "{}: {}".format(type(exc).__name__, exc),
                            )
                        finally:
                            final_image = None
                    common = None

            interval = int(config["performance"]["garbage_collect_interval"])
            if interval > 0 and record_number % interval == 0:
                gc.collect()
            if bar is not None:
                failed = sum(item["failed"] for item in statistics.values())
                bar.set_postfix({"failed_outputs": failed}, refresh=False)
                bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    all_groups_valid = True
    for kernel_size, iterations in combinations:
        group = _group_name(kernel_size, iterations)
        verification = _verify_group(
            group, records, len(rows), output_dir, output_splits, config
        )
        statistics[group]["verification"] = verification
        group_complete = (
            statistics[group]["failed"] == 0
            and verification["count_matches_stage2"]
        )
        statistics[group]["status"] = "complete" if group_complete else "incomplete"
        all_groups_valid = all_groups_valid and group_complete
        LOGGER.info(
            "%s: total=%d success=%d skipped=%d failed=%d verified=%d/%d",
            group,
            statistics[group]["total"],
            statistics[group]["success"],
            statistics[group]["skipped"],
            statistics[group]["failed"],
            verification["readable_size_valid_count"],
            verification["expected_count"],
        )

    report = {
        "stage": "stage3_morphology_grid",
        "status": "complete" if all_groups_valid else "incomplete",
        "config": str(config_path),
        "stage2_index": str(index_path),
        "stage2_final_image_directory_name": str(
            config["input"]["final_image_directory_name"]
        ),
        "output_dir": str(output_dir),
        "overwrite": bool(overwrite),
        "input_total": len(rows),
        "valid_input_records": len(records),
        "invalid_input_records": invalid_records,
        "input_counts": actual_counts,
        "input_splits": input_splits,
        "output_splits": output_splits,
        "split_mapping": split_mapping,
        "saved_artifacts": "final_yolo_images_only",
        "groups": statistics,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
    }
    report_path = _write_summary(output_dir, report)
    LOGGER.info("Stage 3 summary: %s", report_path)
    return report
