"""Stage 1: full-frame lens ROI extraction and geometry indexing."""

import gc
import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from geometry_dataset_utils import (
    WarningRecorder, configured_path, discover_images, load_class_mapping, load_yaml,
    make_image_id, make_label_path, normalise_class_names, parse_yolo_label,
    read_bgr_image, round_value, write_csv,
)
from roi_extraction import extract_lens_masks


LOGGER = logging.getLogger("lens_defect.stage1_roi_geometry")

GEOMETRY_FIELDS = [
    "image_id", "split", "image_path", "label_path", "geometry_json_path",
    "lens_mask_path", "inner_mask_path", "roi_image_path", "source_width",
    "source_height", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "crop_width",
    "crop_height", "roi_width", "roi_height", "scale_x", "scale_y",
    "resize_applied", "mask_method", "detection_scale", "detection_width",
    "detection_height", "lens_area_ratio", "edge_support", "label_status",
    "annotation_count", "valid_roi_annotation_count", "status", "error_message",
]
ROI_ANNOTATION_FIELDS = [
    "annotation_id", "image_id", "split", "class_id", "class_name",
    "morphology_group", "source_x1", "source_y1", "source_x2", "source_y2",
    "roi_raw_x1", "roi_raw_y1", "roi_raw_x2", "roi_raw_y2", "roi_x1", "roi_y1",
    "roi_x2", "roi_y2", "roi_box_width", "roi_box_height", "roi_box_area",
    "visibility_ratio", "is_valid_roi_box", "transform_status", "source_label_path",
    "source_line_number",
]
REGION_FIELDS = [
    "image_id", "source_annotation_id", "region_type", "x1", "y1", "x2", "y2",
    "mask_coverage_ratio", "background_reference_type", "background_reference_id",
    "valid_pixel_count", "scale_factor", "generation_status",
]


def _artifact_id(image_id, used_ids):
    base = image_id.split("/", 1)[-1].replace("/", "__").replace("\\", "__")
    candidate = base
    if candidate in used_ids:
        candidate = "{}__{}".format(base, hashlib.sha1(image_id.encode("utf-8")).hexdigest()[:8])
    used_ids.add(candidate)
    return candidate


def _prepare_output(config, config_dir):
    output_dir = configured_path(config["paths"]["output_dir"], config_dir)
    options = config["outputs"]
    root_paths = {key: output_dir / str(options[key]) for key in (
        "roi_geometry_csv", "roi_annotations_csv", "evaluation_regions_csv",
        "summary_json", "warning_log"
    )}
    protected = [root_paths[key] for key in (
        "roi_geometry_csv", "roi_annotations_csv", "evaluation_regions_csv", "summary_json"
    )]
    if any(path.exists() for path in protected) and not bool(options.get("overwrite", False)):
        raise FileExistsError("Stage 1 output exists and overwrite is false: {}".format(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, root_paths


def _split_output_paths(output_dir, options, split, artifact_id):
    specs = (
        ("lens_mask_path", "lens_mask_dir", "_lens_mask.png"),
        ("inner_mask_path", "inner_mask_dir", "_inner_mask.png"),
        ("roi_image_path", "roi_image_dir", "_roi.png"),
        ("geometry_json_path", "geometry_dir", "_geometry.json"),
    )
    result = {}
    for key, dir_key, suffix in specs:
        directory = output_dir / split / str(options[dir_key])
        directory.mkdir(parents=True, exist_ok=True)
        result[key] = directory / "{}{}".format(artifact_id, suffix)
    return result


def _save_image(path, image):
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise IOError("OpenCV encode failed: {}".format(path))
    encoded.tofile(str(path))


def _build_full_frame_roi(image, lens_mask, inner_mask):
    if image.shape[:2] != lens_mask.shape[:2] or image.shape[:2] != inner_mask.shape[:2]:
        raise ValueError("Full-frame image and masks must have identical dimensions")
    roi_image = image.copy()
    roi_image[lens_mask == 0] = 0
    return roi_image, lens_mask.copy(), inner_mask.copy(), 1.0, 1.0


def _transform_annotations(annotations, crop_box, scale_x, scale_y, roi_width, roi_height):
    crop_x1, crop_y1, _, _ = crop_box
    rows = []
    for annotation in annotations:
        raw_x1 = (float(annotation["x1"]) - crop_x1) * scale_x
        raw_y1 = (float(annotation["y1"]) - crop_y1) * scale_y
        raw_x2 = (float(annotation["x2"]) - crop_x1) * scale_x
        raw_y2 = (float(annotation["y2"]) - crop_y1) * scale_y
        x1, y1 = min(max(raw_x1, 0.0), roi_width), min(max(raw_y1, 0.0), roi_height)
        x2, y2 = min(max(raw_x2, 0.0), roi_width), min(max(raw_y2, 0.0), roi_height)
        width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
        raw_area = max(0.0, raw_x2 - raw_x1) * max(0.0, raw_y2 - raw_y1)
        area = width * height
        visibility = area / raw_area if raw_area > 0 else 0.0
        valid = width > 0 and height > 0
        status = "inside_roi" if valid and visibility >= 1.0 - 1e-9 else (
            "partially_clipped_to_roi" if valid else "outside_roi")
        rows.append({
            "annotation_id": annotation["annotation_id"], "image_id": annotation["image_id"],
            "split": annotation["split"], "class_id": annotation["class_id"],
            "class_name": annotation["class_name"], "morphology_group": annotation["morphology_group"],
            "source_x1": annotation["x1"], "source_y1": annotation["y1"],
            "source_x2": annotation["x2"], "source_y2": annotation["y2"],
            "roi_raw_x1": round_value(raw_x1), "roi_raw_y1": round_value(raw_y1),
            "roi_raw_x2": round_value(raw_x2), "roi_raw_y2": round_value(raw_y2),
            "roi_x1": round_value(x1), "roi_y1": round_value(y1),
            "roi_x2": round_value(x2), "roi_y2": round_value(y2),
            "roi_box_width": round_value(width), "roi_box_height": round_value(height),
            "roi_box_area": round_value(area), "visibility_ratio": round_value(visibility),
            "is_valid_roi_box": valid, "transform_status": status,
            "source_label_path": annotation["source_label_path"],
            "source_line_number": annotation["source_line_number"],
        })
    return rows


def _box(annotation):
    return tuple(float(annotation[key]) for key in ("roi_x1", "roi_y1", "roi_x2", "roi_y2"))


def _pixel_bounds(box, width, height):
    x1, y1, x2, y2 = box
    return (max(0, min(width, int(math.floor(x1)))),
            max(0, min(height, int(math.floor(y1)))),
            max(0, min(width, int(math.ceil(x2)))),
            max(0, min(height, int(math.ceil(y2)))))


def _expand_box(box, scale, width, height):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (max(0.0, cx - bw * 0.5), max(0.0, cy - bh * 0.5),
            min(float(width), cx + bw * 0.5), min(float(height), cy + bh * 0.5))


def _mask_coverage(mask, box):
    left, top, right, bottom = _pixel_bounds(box, mask.shape[1], mask.shape[0])
    area = (right - left) * (bottom - top)
    return "" if area <= 0 else round_value(np.count_nonzero(mask[top:bottom, left:right]) / float(area))


def _region_row(image_id, annotation_id, kind, box, coverage, ref_type, ref_id,
                valid_count, scale, status):
    coords = ["", "", "", ""] if box is None else [round_value(value) for value in box]
    return {"image_id": image_id, "source_annotation_id": annotation_id,
            "region_type": kind, "x1": coords[0], "y1": coords[1], "x2": coords[2],
            "y2": coords[3], "mask_coverage_ratio": coverage,
            "background_reference_type": ref_type, "background_reference_id": ref_id,
            "valid_pixel_count": valid_count, "scale_factor": scale,
            "generation_status": status}


def _available_mask(annotations, inner_mask, width, height):
    available = (inner_mask > 0).astype(np.uint8)
    for annotation in annotations:
        if not annotation["is_valid_roi_box"]:
            continue
        left, top, right, bottom = _pixel_bounds(_box(annotation), width, height)
        available[top:bottom, left:right] = 0
    return available


def _adaptive_ring(annotation, available, width, height, config):
    own = _box(annotation)
    best = None
    for scale in [float(value) for value in config["surrounding_scale_candidates"]]:
        outer = _expand_box(own, scale, width, height)
        left, top, right, bottom = _pixel_bounds(outer, width, height)
        own_left, own_top, own_right, own_bottom = _pixel_bounds(own, width, height)
        ring = available[top:bottom, left:right].copy()
        il, it = max(left, own_left) - left, max(top, own_top) - top
        ir, ib = min(right, own_right) - left, min(bottom, own_bottom) - top
        if ir > il and ib > it:
            ring[it:ib, il:ir] = 0
        count = int(np.count_nonzero(ring))
        nominal = max(1, (right - left) * (bottom - top) - max(0, ir - il) * max(0, ib - it))
        candidate = {"box": outer, "valid": count, "coverage": round_value(count / float(nominal)),
                     "scale": scale}
        if best is None or count > best["valid"]:
            best = candidate
        if count >= int(config["surrounding_min_valid_pixel_count"]):
            candidate["status"] = "generated_adaptive_ring"
            return candidate
    best["status"] = "unavailable_insufficient_valid_ring_pixels"
    return best


def _shared_patches(image_id, available, config):
    shared = config["shared_background"]
    distance = cv2.distanceTransform(available, cv2.DIST_L2, 5)
    stride = max(1, int(shared["candidate_stride"]))
    ys, xs = np.arange(stride // 2, available.shape[0], stride), np.arange(stride // 2, available.shape[1], stride)
    centers = []
    if xs.size and ys.size:
        scores = distance[np.ix_(ys, xs)].reshape(-1)
        for index in np.argsort(-scores)[:int(shared["max_candidates_per_scale"])]:
            centers.append((int(xs[int(index) % len(xs)]), int(ys[int(index) // len(xs)])))
    selected, rows = [], []
    sequence = [str(value) for value in shared["size_sequence"]][:int(shared["max_patches_per_image"])]
    for number, size_name in enumerate(sequence, 1):
        found = None
        base_w, base_h = [int(value) for value in shared["patch_sizes"][size_name]]
        for scale in [float(value) for value in shared["scale_candidates"]]:
            pw, ph = max(1, round(base_w * scale)), max(1, round(base_h * scale))
            if pw > available.shape[1] or ph > available.shape[0]:
                continue
            required = math.ceil(pw * ph * float(shared["minimum_available_ratio"]))
            for cx, cy in centers:
                left = min(max(0, cx - pw // 2), available.shape[1] - pw)
                top = min(max(0, cy - ph // 2), available.shape[0] - ph)
                box = (left, top, left + pw, top + ph)
                count = int(np.count_nonzero(available[top:top + ph, left:left + pw]))
                overlaps = any(min(box[2], old[2]) > max(box[0], old[0]) and min(box[3], old[3]) > max(box[1], old[1]) for old in selected)
                if count >= required and not (bool(shared.get("avoid_patch_overlap", True)) and overlaps):
                    found = (box, count, scale)
                    break
            if found:
                break
        ref_id = "{}:background:{}:{:02d}".format(image_id, size_name, number)
        if found:
            box, count, scale = found
            selected.append(box)
            rows.append(_region_row(image_id, "", "shared_background_patch", box,
                                    round_value(count / float((box[2]-box[0])*(box[3]-box[1]))),
                                    "shared_background_patch", ref_id, count, scale,
                                    "generated_shared_background_patch"))
        else:
            rows.append(_region_row(image_id, "", "shared_background_patch", None, "",
                                    "shared_background_patch", ref_id, 0, "",
                                    "unavailable_insufficient_background_space"))
    return selected, rows


def _generate_regions(annotations, inner_mask, width, height, config):
    rows, missing = [], 0
    available = _available_mask(annotations, inner_mask, width, height)
    evaluated = [item for item in annotations if item["morphology_group"] != "ignore"]
    patches, patch_rows = _shared_patches(evaluated[0]["image_id"], available, config) if evaluated else ([], [])
    for annotation in evaluated:
        ann_box = _box(annotation)
        ring = _adaptive_ring(annotation, available, width, height, config)
        ring_id = "{}:ring".format(annotation["annotation_id"])
        available_ring = ring["status"] == "generated_adaptive_ring"
        reference_type = "surrounding_ring" if available_ring else ("shared_background_patch" if patches else "unavailable")
        reference_id = ring_id if available_ring else ("{}:background".format(annotation["image_id"]) if patches else "")
        if reference_type == "unavailable":
            missing += 1
        rows.append(_region_row(annotation["image_id"], annotation["annotation_id"],
                                "annotated_box", ann_box, _mask_coverage(inner_mask, ann_box),
                                reference_type, reference_id, "", "",
                                "background_reference_assigned" if reference_id else "unavailable_no_background_reference"))
        rows.append(_region_row(annotation["image_id"], annotation["annotation_id"],
                                "surrounding_ring", ring["box"], ring["coverage"],
                                "surrounding_ring", ring_id, ring["valid"], ring["scale"], ring["status"]))
    rows.extend(patch_rows)
    return rows, missing


def _empty_geometry(image_id, split, image_path, label_path, paths):
    row = {field: "" for field in GEOMETRY_FIELDS}
    row.update(image_id=image_id, split=split, image_path=str(image_path),
               label_path=str(label_path), annotation_count=0, valid_roi_annotation_count=0,
               status="processing", **{key: str(value) for key, value in paths.items()})
    return row


def _write_geometry_json(path, geometry):
    payload = dict(geometry)
    payload.update(
        coordinate_mode="source_full_frame",
        coordinate_convention="x1/y1 inclusive, x2/y2 exclusive",
        source_to_roi_transform={"x": "source_x", "y": "source_y"},
        saved_mask_coordinate_system="source_full_frame",
    )
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run_stage1(config_path):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config_path = Path(config_path).resolve()
    config, config_dir = load_yaml(config_path), config_path.parent
    if not bool(config["geometry"]["preserve_full_frame"]):
        raise ValueError("geometry.preserve_full_frame must be true")
    if bool(config["resize"]["enabled"]):
        raise ValueError("resize.enabled must be false in full-frame Stage 1")
    warnings = WarningRecorder()
    output_dir, root_paths = _prepare_output(config, config_dir)
    dataset_yaml = configured_path(config["paths"]["dataset_yaml"], config_dir)
    labels_root = configured_path(config["paths"]["labels_root"], config_dir)
    mapping_yaml = configured_path(config["paths"]["morphology_mapping"], config_dir)
    dataset_config = load_yaml(dataset_yaml)
    class_names = normalise_class_names(dataset_config.get("names"))
    class_mapping, unknown_policy = load_class_mapping(mapping_yaml)
    discovered = discover_images(dataset_yaml, dataset_config, config["dataset"], warnings)
    geometry_rows, annotation_rows, evaluation_rows = [], [], []
    missing_total, used_ids_by_split = 0, {}
    for item in discovered:
        split, image_path, relative = item["split"], item["image_path"], item["relative_path"]
        image_id = make_image_id(split, relative)
        label_path = make_label_path(labels_root, split, relative)
        artifact = _artifact_id(image_id, used_ids_by_split.setdefault(split, set()))
        paths = _split_output_paths(output_dir, config["outputs"], split, artifact)
        geometry = _empty_geometry(image_id, split, image_path, label_path, paths)
        image = extraction = roi_image = roi_lens_mask = roi_inner_mask = annotations = transformed = regions = None
        try:
            image = read_bgr_image(image_path)
            source_height, source_width = image.shape[:2]
            annotations, label_status = parse_yolo_label(
                label_path, image_id, split, source_width, source_height,
                class_names, class_mapping, unknown_policy, warnings)
            extraction = extract_lens_masks(image, config["mask_extraction"])
            crop_box = (0, 0, source_width, source_height)
            roi_image, roi_lens_mask, roi_inner_mask, scale_x, scale_y = _build_full_frame_roi(
                image, extraction["lens_mask"], extraction["inner_mask"])
            roi_height, roi_width = roi_image.shape[:2]
            if (roi_width, roi_height) != (source_width, source_height):
                raise ValueError("Full-frame output size invariant violated")
            transformed = _transform_annotations(annotations, crop_box, scale_x, scale_y,
                                                 roi_width, roi_height)
            regions, missing = _generate_regions(transformed, roi_inner_mask, roi_width,
                                                 roi_height, config["regions"])
            missing_total += missing
            _save_image(paths["lens_mask_path"], roi_lens_mask)
            _save_image(paths["inner_mask_path"], roi_inner_mask)
            _save_image(paths["roi_image_path"], roi_image)
            annotation_rows.extend(transformed)
            evaluation_rows.extend(regions)
            geometry.update(
                source_width=source_width, source_height=source_height,
                crop_x1=0, crop_y1=0, crop_x2=source_width, crop_y2=source_height,
                crop_width=source_width, crop_height=source_height,
                roi_width=roi_width, roi_height=roi_height, scale_x=1.0, scale_y=1.0,
                resize_applied=False, mask_method=extraction["method"],
                detection_scale=round_value(extraction["detection_scale"]),
                detection_width=extraction["detection_width"],
                detection_height=extraction["detection_height"],
                lens_area_ratio=round_value(extraction["area_ratio"]),
                edge_support=extraction["edge_support"], label_status=label_status,
                annotation_count=len(annotations),
                valid_roi_annotation_count=sum(bool(row["is_valid_roi_box"]) for row in transformed),
                status="success", error_message="",
            )
        except Exception as exc:
            geometry.update(status="error", error_message=str(exc))
            warnings.warn("Stage 1 image failed; continuing {}: {}".format(image_path, exc))
        geometry_rows.append(geometry)
        try:
            _write_geometry_json(paths["geometry_json_path"], geometry)
        except Exception as exc:
            warnings.warn("Geometry JSON save failed {}: {}".format(paths["geometry_json_path"], exc))
        image = extraction = roi_image = roi_lens_mask = roi_inner_mask = annotations = transformed = regions = None
        gc.collect()
    write_csv(root_paths["roi_geometry_csv"], geometry_rows, GEOMETRY_FIELDS)
    write_csv(root_paths["roi_annotations_csv"], annotation_rows, ROI_ANNOTATION_FIELDS)
    write_csv(root_paths["evaluation_regions_csv"], evaluation_rows, REGION_FIELDS)
    summary = {
        "stage": "stage1_roi_geometry_full_frame", "coordinate_mode": "source_full_frame",
        "dataset_yaml": str(dataset_yaml), "labels_root": str(labels_root),
        "output_dir": str(output_dir), "image_count": len(geometry_rows),
        "image_status_counts": dict(sorted(Counter(str(row["status"]) for row in geometry_rows).items())),
        "roi_annotation_count": len(annotation_rows), "evaluation_region_count": len(evaluation_rows),
        "missing_background_reference_count": missing_total,
        "warning_count": len(warnings.messages), "warnings": warnings.messages,
    }
    with root_paths["summary_json"].open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if warnings.messages:
        root_paths["warning_log"].write_text("\n".join(warnings.messages) + "\n", encoding="utf-8")
    LOGGER.info("Stage 1 complete: %s", output_dir)
    return summary
