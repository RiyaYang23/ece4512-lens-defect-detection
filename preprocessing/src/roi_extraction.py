"""Lens-mask extraction kept aligned with the supplied Stage 1 reference."""

import math

import cv2
import numpy as np


def _odd(value, minimum=1):
    size = max(int(value), int(minimum))
    return size if size % 2 == 1 else size + 1


def _ellipse_kernel(size):
    value = _odd(size)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (value, value))


def _foreground_ratio(mask):
    return float(np.count_nonzero(mask)) / float(mask.size)


def _largest_component(mask):
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary, dtype=np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def _remove_small_objects(mask, minimum_area):
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    output = np.zeros_like(binary, dtype=np.uint8)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= int(minimum_area):
            output[labels == label] = 255
    return output


def _fill_small_holes(mask, maximum_area):
    binary = (mask > 0).astype(np.uint8) * 255
    inverse = cv2.bitwise_not(binary)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (inverse > 0).astype(np.uint8), connectivity=8
    )
    output = binary.copy()
    height, width = binary.shape[:2]
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        component_width = int(stats[label, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_border = (
            left == 0 or top == 0 or left + component_width >= width
            or top + component_height >= height
        )
        if not touches_border and area <= int(maximum_area):
            output[labels == label] = 255
    return output


def _make_edges(gray, preprocessing, circle):
    tile_width, tile_height = [int(value) for value in preprocessing["clahe_tile_grid"]]
    clahe = cv2.createCLAHE(
        clipLimit=float(preprocessing["clahe_clip_limit"]),
        tileGridSize=(tile_width, tile_height),
    )
    enhanced = clahe.apply(gray)
    blur_size = _odd(preprocessing["blur_kernel"], minimum=3)
    blurred = cv2.GaussianBlur(enhanced, (blur_size, blur_size), 0)
    edges = cv2.Canny(blurred, int(circle["canny_low"]), int(circle["canny_high"]))
    cutoff = max(1, min(gray.shape[0], int(gray.shape[0] * float(circle["max_search_y_ratio"]))))
    edges[cutoff:, :] = 0
    return blurred, edges


def _draw_circle(shape, center_x, center_y, radius):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, (int(round(center_x)), int(round(center_y))),
               max(1, int(round(radius))), 255, thickness=-1)
    return mask


def _circle_edge_support(edges, center_x, center_y, radius, half_width):
    height, width = edges.shape[:2]
    half_width = max(1, int(half_width))
    radii = np.arange(max(1.0, radius - half_width), radius + half_width + 1.0,
                      1.0, dtype=np.float32)
    angle_count = max(180, int(2.0 * math.pi * radius))
    angles = np.linspace(0.0, 2.0 * math.pi, angle_count, endpoint=False,
                         dtype=np.float32)
    xs = np.rint(center_x + radii[:, None] * np.cos(angles)[None, :]).astype(np.int32)
    ys = np.rint(center_y + radii[:, None] * np.sin(angles)[None, :]).astype(np.int32)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not np.any(valid):
        return 0.0
    return float(np.count_nonzero(edges[ys[valid], xs[valid]] > 0)) / float(np.count_nonzero(valid))


def _outside_ratio(center_x, center_y, radius, width, height):
    outside = max(0.0, radius - center_x)
    outside += max(0.0, center_x + radius - float(width - 1))
    outside += max(0.0, radius - center_y)
    outside += max(0.0, center_y + radius - float(height - 1))
    return outside / max(radius, 1.0)


def _find_circle(edges, config, quality):
    height, width = edges.shape[:2]
    minimum_dimension = min(height, width)
    minimum_radius = max(1, int(minimum_dimension * float(config["min_radius_ratio"])))
    maximum_radius = max(minimum_radius + 1, int(minimum_dimension * float(config["max_radius_ratio"])))
    circles = cv2.HoughCircles(
        edges, cv2.HOUGH_GRADIENT, dp=float(config["hough_dp"]),
        minDist=max(1, int(minimum_dimension * float(config["hough_min_dist_ratio"]))),
        param1=float(config["hough_param1"]), param2=float(config["hough_param2"]),
        minRadius=minimum_radius, maxRadius=maximum_radius,
    )
    if circles is None:
        return None
    target_radius = (minimum_radius + maximum_radius) * 0.5
    radius_range = max(maximum_radius - minimum_radius, 1)
    best, best_score = None, -float("inf")
    for center_x, center_y, radius in np.squeeze(circles, axis=0):
        x_ratio, y_ratio = float(center_x) / width, float(center_y) / height
        if not float(config["min_center_x_ratio"]) <= x_ratio <= float(config["max_center_x_ratio"]):
            continue
        if not float(config["min_center_y_ratio"]) <= y_ratio <= float(config["max_center_y_ratio"]):
            continue
        outside = _outside_ratio(float(center_x), float(center_y), float(radius), width, height)
        if outside > float(config["max_outside_ratio"]):
            continue
        support = _circle_edge_support(edges, float(center_x), float(center_y),
                                       float(radius), int(config["edge_ring_half_width"]))
        center_penalty = abs(x_ratio - float(config["target_center_x_ratio"]))
        center_penalty += abs(y_ratio - float(config["target_center_y_ratio"]))
        radius_penalty = abs(float(radius) - target_radius) / float(radius_range)
        score = (float(config["edge_support_weight"]) * support
                 - float(config["center_weight"]) * center_penalty
                 - float(config["radius_weight"]) * radius_penalty
                 - float(config["outside_weight"]) * outside)
        mask = _draw_circle((height, width), center_x, center_y, radius)
        area_ratio = _foreground_ratio(mask)
        valid = (float(quality["min_area_ratio"]) <= area_ratio <= float(quality["max_area_ratio"])
                 and support >= float(quality["min_edge_support"]))
        if valid and score > best_score:
            best_score = score
            best = {"mask": mask, "method": "hough_circle", "edge_support": support,
                    "area_ratio": area_ratio, "center_x": float(center_x),
                    "center_y": float(center_y), "radius": float(radius)}
    return best


def _find_ellipse(edges, config, quality):
    height, width = edges.shape[:2]
    minimum_dimension = min(height, width)
    contour_image = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, _ellipse_kernel(config["contour_closing_kernel"])
    )
    contour_image = cv2.dilate(
        contour_image, _ellipse_kernel(config["contour_dilation_kernel"]), iterations=1
    )
    contours, _ = cv2.findContours(contour_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    target_area = (float(quality["min_area_ratio"]) + float(quality["max_area_ratio"])) * 0.5
    best, best_score = None, float("inf")
    for contour in contours:
        if len(contour) < 5:
            continue
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        major, minor = max(float(axis_a), float(axis_b)), min(float(axis_a), float(axis_b))
        if minor <= 0.0 or major / minor > float(config["max_aspect_ratio"]):
            continue
        average_radius = 0.25 * (major + minor)
        if not minimum_dimension * float(config["min_radius_ratio"]) <= average_radius <= minimum_dimension * float(config["max_radius_ratio"]):
            continue
        if float(center_y) > height * float(config["max_search_y_ratio"]):
            continue
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(mask, (int(round(center_x)), int(round(center_y))),
                    (max(1, int(round(axis_a * 0.5))), max(1, int(round(axis_b * 0.5)))),
                    float(angle), 0, 360, 255, thickness=-1)
        area_ratio = _foreground_ratio(mask)
        if not float(quality["min_area_ratio"]) <= area_ratio <= float(quality["max_area_ratio"]):
            continue
        score = abs(area_ratio - target_area)
        score += float(config["center_weight"]) * abs(float(center_x) / width - 0.5)
        score += float(config["upper_weight"]) * max(0.0, float(center_y) / height - 0.55)
        score += float(config["aspect_weight"]) * abs(1.0 - minor / major)
        if score < best_score:
            best_score = score
            best = {"mask": mask, "method": "fitted_ellipse", "edge_support": "",
                    "area_ratio": area_ratio, "center_x": float(center_x),
                    "center_y": float(center_y), "radius": average_radius}
    return best


def _otsu_candidate(blurred, inverse):
    threshold_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blurred, 0, 255, threshold_type + cv2.THRESH_OTSU)
    return mask


def _otsu_fallback(blurred, config, quality):
    target_area = (float(quality["min_area_ratio"]) + float(quality["max_area_ratio"])) * 0.5
    candidates = [_otsu_candidate(blurred, False), _otsu_candidate(blurred, True)]
    initial = min(candidates, key=lambda mask: abs(_foreground_ratio(mask) - target_area))
    closed = cv2.morphologyEx(initial, cv2.MORPH_CLOSE, _ellipse_kernel(config["closing_kernel"]))
    cleaned = _remove_small_objects(closed, int(config["min_object_area"]))
    filled = _fill_small_holes(cleaned, int(config["max_hole_area"]))
    mask = _largest_component(filled)
    return {"mask": mask, "method": "otsu_largest_component", "edge_support": "",
            "area_ratio": _foreground_ratio(mask), "center_x": "", "center_y": "", "radius": ""}


def extract_lens_masks(image_bgr, config):
    """Extract lens and eroded inner masks from an original BGR image."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr cannot be empty")
    source_height, source_width = image_bgr.shape[:2]
    maximum_dimension = int(config["preprocessing"]["detection_max_dimension"])
    if maximum_dimension <= 0:
        raise ValueError("detection_max_dimension must be positive")
    detection_scale = min(1.0, float(maximum_dimension) / float(max(source_height, source_width)))
    if detection_scale < 1.0:
        detection_width = max(1, int(round(source_width * detection_scale)))
        detection_height = max(1, int(round(source_height * detection_scale)))
        detection_image = cv2.resize(image_bgr, (detection_width, detection_height),
                                     interpolation=cv2.INTER_AREA)
    else:
        detection_image = image_bgr
    gray = cv2.cvtColor(detection_image, cv2.COLOR_BGR2GRAY)
    blurred, edges = _make_edges(gray, config["preprocessing"], config["circle"])
    result = _find_circle(edges, config["circle"], config["quality"]) if bool(config["circle"].get("enabled", True)) else None
    if result is None and bool(config["ellipse"].get("enabled", True)):
        result = _find_ellipse(edges, config["ellipse"], config["quality"])
    if result is None:
        result = _otsu_fallback(blurred, config["fallback"], config["quality"])
    detection_mask = result["mask"]
    if detection_scale < 1.0:
        lens_mask = cv2.resize(detection_mask, (source_width, source_height),
                               interpolation=cv2.INTER_NEAREST)
    else:
        lens_mask = detection_mask
    if np.count_nonzero(lens_mask) == 0:
        raise ValueError("lens mask is empty")
    inner_mask = cv2.erode(
        lens_mask, _ellipse_kernel(config["inner_mask"]["erosion_kernel"]),
        iterations=int(config["inner_mask"]["erosion_iterations"]),
    )
    cv2.bitwise_and(inner_mask, lens_mask, dst=inner_mask)
    result.update(lens_mask=lens_mask, inner_mask=inner_mask,
                  detection_scale=detection_scale, detection_width=int(gray.shape[1]),
                  detection_height=int(gray.shape[0]), area_ratio=_foreground_ratio(lens_mask))
    for key in ("center_x", "center_y", "radius"):
        if result[key] != "":
            result[key] = float(result[key]) / detection_scale
    result.pop("mask", None)
    return result
