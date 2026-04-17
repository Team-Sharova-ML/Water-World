"""
Final self-contained Sketch Factory pipeline for the Streamlit V8 demo.

What this file includes:
1. One complete pipeline module instead of separate experimental versions.
2. ArUco-based page alignment with the same landscape normalization used in the PoC.
3. Auto-detection of creature type from the warped scan: fish, ray, or octopus.
4. Creature-specific procedural animation.
5. Stable segmentation strategy:
   - fish / ray: template-guided GrabCut
   - octopus: ECC-registered silhouette cutout
6. Unicode-safe OpenCV I/O for Windows and Streamlit deployment friendliness.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
from rembg import remove


ARUCO_DICTIONARIES = (
    ("DICT_4X4_50", cv2.aruco.DICT_4X4_50),
    ("DICT_5X5_100", cv2.aruco.DICT_5X5_100),
    ("DICT_6X6_250", cv2.aruco.DICT_6X6_250),
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_INPUTS = {
    "fish": "raw_dolphin.jpg",
    "ray": "raw_ray.png",
    "octopus": "raw_octopus_clean.png",
}
TEMPLATE_FILENAMES = {
    "fish": "Дельфин.png",
    "ray": "Скат.png",
    "octopus": "Осьминог.png",
}
CREATURE_TYPES = ("fish", "ray", "octopus")


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_image_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if decoded is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return decoded


def write_image_unicode(path: Path, image: np.ndarray) -> None:
    ensure_directory(path.parent)
    suffix = path.suffix.lower()
    encode_suffix = ".jpg" if suffix in {".jpg", ".jpeg"} else suffix
    if encode_suffix not in {".png", ".jpg", ".bmp", ".tif", ".tiff", ".webp"}:
        encode_suffix = ".png"

    success, encoded = cv2.imencode(encode_suffix, image)
    if not success:
        raise RuntimeError(f"Failed to encode image for saving: {path}")
    path.write_bytes(encoded.tobytes())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_input_path(input_arg: str | None, inputs_dir: Path, creature: str) -> Path:
    if input_arg is not None:
        input_path = Path(input_arg)
        if not input_path.is_absolute():
            input_path = (Path.cwd() / input_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input image not found: {input_path}")
        return input_path

    preferred_name = DEFAULT_INPUTS.get(creature, "raw_dolphin.jpg")
    preferred_path = inputs_dir / preferred_name
    if preferred_path.exists():
        return preferred_path

    fallback_default = inputs_dir / "raw_dolphin.jpg"
    if fallback_default.exists():
        return fallback_default

    candidates = sorted(
        path for path in inputs_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(
            f"No input image found. Expected {preferred_path} or at least one image inside {inputs_dir}."
        )
    return candidates[0]


def resolve_template_path(project_root: Path, creature: str) -> Path:
    template_dir = project_root / "ground_truth" / "Рисунки тесты" / "Шаблоны"
    template_path = template_dir / TEMPLATE_FILENAMES[creature]
    if not template_path.exists():
        raise FileNotFoundError(f"Template not found for creature '{creature}': {template_path}")
    return template_path


def detect_markers(gray_image: np.ndarray) -> tuple[str, list[np.ndarray], np.ndarray | None]:
    best_name = ""
    best_corners: list[np.ndarray] = []
    best_ids: np.ndarray | None = None

    for dictionary_name, dictionary_id in ARUCO_DICTIONARIES:
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)

        if hasattr(cv2.aruco, "ArucoDetector"):
            parameters = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(dictionary, parameters)
            corners, ids, _ = detector.detectMarkers(gray_image)
        else:
            parameters = cv2.aruco.DetectorParameters_create()
            corners, ids, _ = cv2.aruco.detectMarkers(gray_image, dictionary, parameters=parameters)

        count = 0 if ids is None else len(ids)
        if count > len(best_corners):
            best_name = dictionary_name
            best_corners = corners
            best_ids = ids

        if count >= 4:
            return dictionary_name, corners, ids

    return best_name, best_corners, best_ids


def compute_marker_centers(corners: list[np.ndarray]) -> np.ndarray:
    return np.array([corner.reshape(-1, 2).mean(axis=0) for corner in corners], dtype=np.float32)


def select_four_corner_markers(points: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray:
    if len(points) < 4:
        raise ValueError(f"At least 4 points are required, got {len(points)}.")

    image_height, image_width = image_shape[:2]
    image_corners = np.array(
        [
            [0.0, 0.0],
            [image_width - 1.0, 0.0],
            [image_width - 1.0, image_height - 1.0],
            [0.0, image_height - 1.0],
        ],
        dtype=np.float32,
    )

    remaining_indices = list(range(len(points)))
    selected_points = []

    for corner in image_corners:
        distances = [np.linalg.norm(points[index] - corner) for index in remaining_indices]
        best_local_index = int(np.argmin(distances))
        selected_index = remaining_indices.pop(best_local_index)
        selected_points.append(points[selected_index])

    return np.array(selected_points, dtype=np.float32)


def order_points_clockwise(points: np.ndarray) -> np.ndarray:
    if points.shape != (4, 2):
        raise ValueError(f"Expected shape (4, 2), got {points.shape}.")

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def warp_from_detected_markers(image: np.ndarray) -> np.ndarray:
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary_name, corners, ids = detect_markers(gray_image)
    detected_count = 0 if ids is None else len(ids)

    if detected_count < 4:
        raise RuntimeError(
            "Failed to detect 4 ArUco markers. "
            f"Best result was {detected_count} marker(s) using {dictionary_name or 'no dictionary'}."
        )

    marker_centers = compute_marker_centers(corners)
    if len(marker_centers) > 4:
        marker_centers = select_four_corner_markers(marker_centers, image.shape)

    source_points = order_points_clockwise(marker_centers)

    width_top = np.linalg.norm(source_points[1] - source_points[0])
    width_bottom = np.linalg.norm(source_points[2] - source_points[3])
    height_right = np.linalg.norm(source_points[2] - source_points[1])
    height_left = np.linalg.norm(source_points[3] - source_points[0])

    warped_width = max(int(round(max(width_top, width_bottom))), 1)
    warped_height = max(int(round(max(height_left, height_right))), 1)

    destination_points = np.array(
        [
            [0.0, 0.0],
            [warped_width - 1.0, 0.0],
            [warped_width - 1.0, warped_height - 1.0],
            [0.0, warped_height - 1.0],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(source_points, destination_points)
    warped = cv2.warpPerspective(
        image,
        transform,
        (warped_width, warped_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if warped.shape[0] > warped.shape[1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        warped = cv2.flip(warped, 0)

    return warped


def detect_and_warp(input_path: Path, output_path: Path) -> np.ndarray:
    image = read_image_unicode(input_path, cv2.IMREAD_COLOR)
    warped = warp_from_detected_markers(image)
    write_image_unicode(output_path, warped)
    return warped


def decode_png_bytes_to_bgra(png_bytes: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise RuntimeError("Failed to decode the RGBA image returned by rembg.")

    if decoded.ndim == 2:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGRA)
    elif decoded.shape[2] == 3:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2BGRA)

    if decoded.shape[2] != 4:
        raise RuntimeError("Expected a 4-channel image after background removal.")

    return decoded


def crop_to_alpha_bounds(bgra_image: np.ndarray, padding: int) -> np.ndarray:
    alpha = bgra_image[:, :, 3]
    non_transparent = alpha > 0

    if not np.any(non_transparent):
        raise RuntimeError("Segmentation returned a fully transparent image.")

    ys, xs = np.where(non_transparent)
    min_y = max(int(ys.min()) - padding, 0)
    max_y = min(int(ys.max()) + padding + 1, bgra_image.shape[0])
    min_x = max(int(xs.min()) - padding, 0)
    max_x = min(int(xs.max()) + padding + 1, bgra_image.shape[1])

    return bgra_image[min_y:max_y, min_x:max_x]


def build_creature_mask_from_template(template_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    _, dark_lines = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    dark_lines = cv2.morphologyEx(
        dark_lines,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    height, width = gray.shape[:2]
    image_area = float(height * width)

    margin_x = int(width * 0.08)
    margin_y = int(height * 0.08)
    inner_mask = np.zeros_like(dark_lines)
    inner_mask[margin_y : height - margin_y, margin_x : width - margin_x] = 255
    inner_lines = cv2.bitwise_and(dark_lines, inner_mask)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(inner_lines, connectivity=8)
    if component_count <= 1:
        raise RuntimeError("No internal line components found in template.")

    largest_label = None
    largest_score = -float("inf")
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    for label in range(1, component_count):
        x, y, box_w, box_h, area = stats[label]
        if area < image_area * 0.001:
            continue
        if box_w > width * 0.7 and box_h > height * 0.7:
            continue

        center = np.array([x + (box_w / 2.0), y + (box_h / 2.0)], dtype=np.float32)
        center_distance = np.linalg.norm(center - image_center) / max(np.linalg.norm(image_center), 1.0)
        score = area - (center_distance * image_area * 0.03)

        if score > largest_score:
            largest_score = score
            largest_label = label

    if largest_label is None:
        raise RuntimeError("Failed to isolate the main creature linework from the template.")

    main_line_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    thick_lines = cv2.morphologyEx(
        main_line_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    thick_lines = cv2.dilate(
        thick_lines,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    contours, _ = cv2.findContours(thick_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contours found after thickening template linework.")

    best_contour = max(contours, key=cv2.contourArea)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [best_contour], -1, 255, thickness=cv2.FILLED)
    mask = cv2.bitwise_or(mask, cv2.dilate(main_line_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))))

    support_mask = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(inner_lines, connectivity=8)
    for label in range(1, component_count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < 5:
            continue

        component = labels == label
        if np.any(support_mask[component] > 0):
            mask[component] = 255

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    return mask


def extract_non_paper_mask(warped_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    blur_sigma = max(min(warped_bgr.shape[:2]) / 40.0, 7.0)
    paper_estimate = cv2.GaussianBlur(gray, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    dark_detail = paper_estimate.astype(np.int16) - gray.astype(np.int16)

    non_paper = np.where(
        (dark_detail > 10) | (saturation > 35) | (gray < 80),
        255,
        0,
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    non_paper = cv2.morphologyEx(non_paper, cv2.MORPH_CLOSE, kernel)
    non_paper = cv2.morphologyEx(non_paper, cv2.MORPH_OPEN, kernel)
    return non_paper


def iterate_template_variants(template_bgr: np.ndarray) -> list[np.ndarray]:
    return [
        template_bgr,
        cv2.flip(template_bgr, 0),
        cv2.flip(template_bgr, 1),
        cv2.rotate(template_bgr, cv2.ROTATE_180),
    ]


def remove_background_with_rembg(warped_bgr: np.ndarray, output_path: Path, padding: int = 20) -> np.ndarray:
    success, encoded_png = cv2.imencode(".png", warped_bgr)
    if not success:
        raise RuntimeError("Failed to encode the warped image before background removal.")

    result_bytes = remove(encoded_png.tobytes())
    creature_bgra = decode_png_bytes_to_bgra(result_bytes)
    cropped = crop_to_alpha_bounds(creature_bgra, padding=padding)
    write_image_unicode(output_path, cropped)
    return cropped


def extract_template_region_layers(template_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    _, line_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    line_mask = cv2.morphologyEx(
        line_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    line_mask = cv2.dilate(
        line_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    height, width = gray.shape[:2]
    margin_x = int(width * 0.08)
    margin_y = int(height * 0.08)
    inner_region = np.zeros((height, width), dtype=np.uint8)
    inner_region[margin_y : height - margin_y, margin_x : width - margin_x] = 255

    line_mask = cv2.bitwise_and(line_mask, inner_region)
    open_space = np.where((inner_region > 0) & (line_mask == 0), 255, 0).astype(np.uint8)

    search_window = open_space[
        margin_y : max(margin_y + 1, height // 4),
        margin_x : max(margin_x + 1, width // 4),
    ]
    seed_candidates = np.argwhere(search_window > 0)
    if len(seed_candidates) == 0:
        raise RuntimeError("Failed to find a background seed for template region extraction.")

    seed_y = int(seed_candidates[0][0] + margin_y)
    seed_x = int(seed_candidates[0][1] + margin_x)

    flood = open_space.copy()
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (seed_x, seed_y), 128)

    enclosed = np.where((open_space == 255) & (flood != 128), 255, 0).astype(np.uint8)
    return line_mask, enclosed


def build_template_seed_mask(template_bgr: np.ndarray, creature: str) -> tuple[np.ndarray, np.ndarray]:
    if creature == "octopus":
        line_mask, enclosed = extract_template_region_layers(template_bgr)
        mask = cv2.bitwise_or(line_mask, enclosed)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        return mask, line_mask

    mask = build_creature_mask_from_template(template_bgr)
    line_mask = cv2.Canny(cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY), 40, 120)
    line_mask = cv2.dilate(
        line_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    return mask, line_mask


def select_best_template_variant_for_grabcut(
    project_root: Path,
    creature: str,
    warped_bgr: np.ndarray,
) -> dict[str, Any]:
    template_path = resolve_template_path(project_root, creature)
    template_bgr = read_image_unicode(template_path, cv2.IMREAD_COLOR)
    template_warped = warp_from_detected_markers(template_bgr)
    target_height, target_width = warped_bgr.shape[:2]
    content_mask = extract_non_paper_mask(warped_bgr)

    best_result: dict[str, Any] | None = None
    for index, variant in enumerate(iterate_template_variants(template_warped)):
        if variant.shape[:2] != (target_height, target_width):
            variant = cv2.resize(variant, (target_width, target_height), interpolation=cv2.INTER_AREA)

        template_mask, line_mask = build_template_seed_mask(variant, creature)
        overlap = np.count_nonzero((template_mask > 0) & (content_mask > 0))
        inside_ratio = overlap / max(np.count_nonzero(template_mask), 1)
        precision = overlap / max(np.count_nonzero(content_mask), 1)
        score = (0.75 * inside_ratio) + (0.25 * precision)

        candidate = {
            "index": index,
            "variant_bgr": variant,
            "template_mask": template_mask,
            "line_mask": line_mask,
            "score": float(score),
        }
        if best_result is None or candidate["score"] > best_result["score"]:
            best_result = candidate

    if best_result is None or best_result["score"] <= 0.01:
        raise RuntimeError("Template matching confidence is too low for GrabCut seeding.")

    return best_result


def estimate_paper_lab(warped_bgr: np.ndarray, template_mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

    dilated_mask = cv2.dilate(
        template_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        iterations=1,
    )
    paper_candidates = (dilated_mask == 0) & (gray > 160) & (hsv[:, :, 1] < 40)
    if np.count_nonzero(paper_candidates) < 200:
        paper_candidates = (gray > 160) & (hsv[:, :, 1] < 45)
    if np.count_nonzero(paper_candidates) < 50:
        return np.array([200.0, 128.0, 128.0], dtype=np.float32)

    return np.median(lab[paper_candidates], axis=0).astype(np.float32)


def filter_alpha_components(alpha_mask: np.ndarray, support_mask: np.ndarray) -> np.ndarray:
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_mask, connectivity=8)
    filtered = np.zeros_like(alpha_mask)
    min_area = max(12, int(alpha_mask.shape[0] * alpha_mask.shape[1] * 0.00015))

    for label in range(1, component_count):
        component = labels == label
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        if np.any(support_mask[component] > 0):
            filtered[component] = 255

    return filtered


def run_template_guided_grabcut(
    warped_bgr: np.ndarray,
    creature: str,
    template_mask: np.ndarray,
    line_mask: np.ndarray,
    grabcut_iter: int = 5,
) -> np.ndarray:
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    non_paper = extract_non_paper_mask(warped_bgr)

    paper_lab = estimate_paper_lab(warped_bgr, template_mask)
    paper_distance = np.linalg.norm(lab - paper_lab.reshape(1, 1, 3), axis=2)

    probable_fg = cv2.dilate(
        template_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
        iterations=1,
    )
    sure_fg_core = cv2.erode(
        template_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    )

    if creature == "octopus":
        sure_fg_core = cv2.bitwise_or(
            sure_fg_core,
            cv2.dilate(line_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1),
        )

    strong_fg = np.where(
        ((sure_fg_core > 0) & (non_paper > 0))
        | ((line_mask > 0) & (gray < 170))
        | ((template_mask > 0) & (paper_distance > 18.0) & ((hsv[:, :, 1] > 40) | (gray < 130))),
        255,
        0,
    ).astype(np.uint8)
    strong_fg = cv2.morphologyEx(
        strong_fg,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    paper_like_inside = (
        (template_mask > 0)
        & (paper_distance < 13.5)
        & (hsv[:, :, 1] < 28)
        & (gray > 150)
        & (line_mask == 0)
    )

    grabcut_mask = np.full(template_mask.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    grabcut_mask[probable_fg == 0] = cv2.GC_BGD
    grabcut_mask[probable_fg > 0] = cv2.GC_PR_FGD
    grabcut_mask[paper_like_inside] = cv2.GC_PR_BGD
    grabcut_mask[strong_fg > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(
        warped_bgr,
        grabcut_mask,
        None,
        bgd_model,
        fgd_model,
        grabcut_iter,
        cv2.GC_INIT_WITH_MASK,
    )

    alpha_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    support_mask = cv2.dilate(
        template_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        iterations=1,
    )
    alpha_mask = cv2.bitwise_and(alpha_mask, support_mask)
    alpha_mask = cv2.bitwise_or(
        alpha_mask,
        cv2.bitwise_and(
            cv2.dilate(line_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1),
            template_mask,
        ),
    )
    alpha_mask = filter_alpha_components(alpha_mask, support_mask)
    alpha_mask = cv2.morphologyEx(
        alpha_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    alpha_mask = cv2.morphologyEx(
        alpha_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    return alpha_mask


def remove_background_with_template_grabcut(
    warped_bgr: np.ndarray,
    creature: str,
    project_root: Path,
    output_path: Path,
    template_mask_path: Path,
    grabcut_mask_path: Path,
    padding: int = 20,
    grabcut_iter: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    best_template = select_best_template_variant_for_grabcut(project_root, creature, warped_bgr)
    template_mask = best_template["template_mask"]
    line_mask = best_template["line_mask"]

    alpha_mask = run_template_guided_grabcut(
        warped_bgr,
        creature=creature,
        template_mask=template_mask,
        line_mask=line_mask,
        grabcut_iter=grabcut_iter,
    )

    creature_bgra = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2BGRA)
    creature_bgra[:, :, 3] = alpha_mask
    cropped = crop_to_alpha_bounds(creature_bgra, padding=padding)

    write_image_unicode(template_mask_path, template_mask)
    write_image_unicode(grabcut_mask_path, alpha_mask)
    write_image_unicode(output_path, cropped)

    return cropped, {
        "template_match_score": round(float(best_template["score"]), 6),
        "template_variant_index": int(best_template["index"]),
        "segmentation_mode": "template_grabcut",
    }


def remove_background_v6(
    warped_bgr: np.ndarray,
    creature: str,
    project_root: Path,
    outputs_dir: Path,
    padding: int = 20,
    grabcut_iter: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    segmented_path = outputs_dir / "2_segmented.png"
    template_mask_path = outputs_dir / "2a_template_mask.png"
    grabcut_mask_path = outputs_dir / "2b_grabcut_mask.png"

    try:
        return remove_background_with_template_grabcut(
            warped_bgr=warped_bgr,
            creature=creature,
            project_root=project_root,
            output_path=segmented_path,
            template_mask_path=template_mask_path,
            grabcut_mask_path=grabcut_mask_path,
            padding=padding,
            grabcut_iter=grabcut_iter,
        )
    except Exception as exc:
        cropped = remove_background_with_rembg(warped_bgr, segmented_path, padding=padding)
        write_image_unicode(template_mask_path, np.zeros(warped_bgr.shape[:2], dtype=np.uint8))
        write_image_unicode(grabcut_mask_path, cropped[:, :, 3])
        return cropped, {
            "segmentation_mode": "rembg_fallback",
            "fallback_reason": str(exc),
        }


def select_best_template_variant_for_silhouette(
    project_root: Path,
    creature: str,
    warped_bgr: np.ndarray,
) -> dict[str, Any]:
    template_path = resolve_template_path(project_root, creature)
    template_bgr = read_image_unicode(template_path, cv2.IMREAD_COLOR)
    template_warped = warp_from_detected_markers(template_bgr)
    target_height, target_width = warped_bgr.shape[:2]
    content_mask = extract_non_paper_mask(warped_bgr)

    best_result: dict[str, Any] | None = None
    for index, variant in enumerate(iterate_template_variants(template_warped)):
        if variant.shape[:2] != (target_height, target_width):
            variant = cv2.resize(variant, (target_width, target_height), interpolation=cv2.INTER_AREA)

        silhouette_mask = build_creature_mask_from_template(variant)
        overlap = np.count_nonzero((silhouette_mask > 0) & (content_mask > 0))
        inside_ratio = overlap / max(np.count_nonzero(silhouette_mask), 1)
        precision = overlap / max(np.count_nonzero(content_mask), 1)
        score = (0.75 * inside_ratio) + (0.25 * precision)

        candidate = {
            "index": index,
            "variant_bgr": variant,
            "silhouette_mask": silhouette_mask,
            "score": float(score),
        }
        if best_result is None or candidate["score"] > best_result["score"]:
            best_result = candidate

    if best_result is None or best_result["score"] <= 0.01:
        raise RuntimeError("Template matching confidence is too low for silhouette cutout.")

    return best_result


def detect_creature_from_warped(warped_bgr: np.ndarray, project_root: Path) -> tuple[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}

    for creature in CREATURE_TYPES:
        try:
            best_template = select_best_template_variant_for_silhouette(project_root, creature, warped_bgr)
            scores[creature] = {
                "score": round(float(best_template["score"]), 6),
                "template_variant_index": int(best_template["index"]),
                "status": "ok",
            }
        except Exception as exc:
            scores[creature] = {
                "score": 0.0,
                "template_variant_index": None,
                "status": f"failed: {exc}",
            }

    best_creature = max(CREATURE_TYPES, key=lambda name: scores[name]["score"])
    sorted_scores = sorted((scores[name]["score"] for name in CREATURE_TYPES), reverse=True)
    confidence_gap = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]

    return best_creature, {
        "mode": "template_shape_matching",
        "scores": scores,
        "selected_creature": best_creature,
        "confidence_gap": round(float(confidence_gap), 6),
    }


def register_template_with_ecc(
    variant_bgr: np.ndarray,
    variant_mask: np.ndarray,
    warped_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    height, width = warped_bgr.shape[:2]
    target_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    source_gray = cv2.cvtColor(variant_bgr, cv2.COLOR_BGR2GRAY)

    target_gray = cv2.GaussianBlur(target_gray, (5, 5), 0).astype(np.float32) / 255.0
    source_gray = cv2.GaussianBlur(source_gray, (5, 5), 0).astype(np.float32) / 255.0

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    ecc_info = {
        "ecc_applied": False,
        "ecc_score": None,
        "ecc_error": None,
    }

    mask_for_ecc = cv2.dilate(
        variant_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)),
        iterations=1,
    )

    try:
        ecc_score, warp_matrix = cv2.findTransformECC(
            target_gray,
            source_gray,
            warp_matrix,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=mask_for_ecc,
            gaussFiltSize=5,
        )
        ecc_info["ecc_applied"] = True
        ecc_info["ecc_score"] = round(float(ecc_score), 6)
    except cv2.error as exc:
        ecc_info["ecc_error"] = str(exc)

    registered_bgr = cv2.warpAffine(
        variant_bgr,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    registered_mask = cv2.warpAffine(
        variant_mask,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return registered_bgr, registered_mask, ecc_info


def filter_mask_to_main_component(alpha_mask: np.ndarray) -> np.ndarray:
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_mask, connectivity=8)
    if component_count <= 1:
        return alpha_mask

    best_label = max(range(1, component_count), key=lambda label: stats[label, cv2.CC_STAT_AREA])
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def build_octopus_silhouette_cutout(
    warped_bgr: np.ndarray,
    project_root: Path,
    outputs_dir: Path,
    padding: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    best_template = select_best_template_variant_for_silhouette(project_root, "octopus", warped_bgr)
    registered_template, registered_mask, ecc_info = register_template_with_ecc(
        best_template["variant_bgr"],
        best_template["silhouette_mask"],
        warped_bgr,
    )

    alpha_mask = cv2.morphologyEx(
        registered_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    alpha_mask = filter_mask_to_main_component(alpha_mask)
    alpha_mask = cv2.dilate(
        alpha_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    creature_bgra = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2BGRA)
    creature_bgra[:, :, 3] = alpha_mask
    cropped = crop_to_alpha_bounds(creature_bgra, padding=padding)

    write_image_unicode(outputs_dir / "2a_registered_template.png", registered_template)
    write_image_unicode(outputs_dir / "2b_registered_silhouette.png", alpha_mask)
    write_image_unicode(outputs_dir / "2_segmented.png", cropped)

    return cropped, {
        "segmentation_mode": "ecc_registered_silhouette",
        "template_variant_index": int(best_template["index"]),
        "template_match_score": round(float(best_template["score"]), 6),
        **ecc_info,
    }


def remove_background(
    warped_bgr: np.ndarray,
    creature: str,
    project_root: Path,
    outputs_dir: Path,
    padding: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    if creature == "octopus":
        try:
            return build_octopus_silhouette_cutout(
                warped_bgr=warped_bgr,
                project_root=project_root,
                outputs_dir=outputs_dir,
                padding=padding,
            )
        except Exception as exc:
            segmented_path = outputs_dir / "2_segmented.png"
            cropped = remove_background_with_rembg(warped_bgr, segmented_path, padding=padding)
            write_image_unicode(outputs_dir / "2a_registered_template.png", warped_bgr)
            write_image_unicode(outputs_dir / "2b_registered_silhouette.png", cropped[:, :, 3])
            return cropped, {
                "segmentation_mode": "rembg_fallback",
                "fallback_reason": str(exc),
            }

    return remove_background_v6(
        warped_bgr=warped_bgr,
        creature=creature,
        project_root=project_root,
        outputs_dir=outputs_dir,
        padding=padding,
        grabcut_iter=5,
    )


def generate_animation_frames(
    creature_bgra: np.ndarray,
    creature: str,
    frame_count: int = 30,
    amplitude: float | None = None,
    cycles_across_body: float = 0.8,
) -> list[np.ndarray]:
    if creature_bgra.ndim != 3 or creature_bgra.shape[2] != 4:
        raise ValueError("Expected a BGRA image with shape (H, W, 4).")
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")

    height, width = creature_bgra.shape[:2]
    amplitude = float(width * 0.08 if amplitude is None else amplitude)

    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x, y)
    angular_frequency = (2.0 * math.pi * cycles_across_body) / max(width - 1, 1)
    phase_step = (2.0 * math.pi) / frame_count

    frames: list[np.ndarray] = []
    for frame_index in range(frame_count):
        phase = frame_index * phase_step
        remap_x = x_grid.astype(np.float32)

        if creature == "fish":
            normalized_x = x_grid / max(width - 1, 1)
            envelope = (1.0 - normalized_x) ** 1.8
            displacement = amplitude * envelope * np.sin((angular_frequency * x_grid) + phase)
            remap_y = y_grid - displacement
        elif creature == "ray":
            y_center = height / 2.0
            normalized_y = np.abs(y_grid - y_center) / max(height / 2.0, 1.0)
            envelope = normalized_y ** 1.5
            displacement = amplitude * envelope * np.sin((angular_frequency * x_grid) + phase)
            remap_y = y_grid - displacement
        elif creature == "octopus":
            normalized_x = x_grid / max(width - 1, 1)
            normalized_y = y_grid / max(height - 1, 1)

            head_mask = np.clip(1.0 - (normalized_y / 0.5), 0.0, 1.0) ** 2.0
            tentacle_mask = np.clip((normalized_y - 0.35) / 0.65, 0.0, 1.0) ** 1.6

            bobbing = amplitude * 0.18 * np.sin(phase)
            head_breath = amplitude * 0.12 * head_mask * np.sin(phase)
            tentacle_stretch = amplitude * 0.55 * tentacle_mask * np.sin(phase)

            tentacle_wave = np.sin((2.0 * math.pi * 3.5 * normalized_x) + phase)
            tentacle_sway = amplitude * 0.32 * tentacle_mask * tentacle_wave

            center_offset = (x_grid - (width / 2.0)) / max(width / 2.0, 1.0)
            head_squeeze = amplitude * 0.06 * head_mask * center_offset * np.sin(phase)

            remap_x = (x_grid + tentacle_sway + head_squeeze).astype(np.float32)
            remap_y = y_grid - bobbing - head_breath + tentacle_stretch
        else:
            raise ValueError(f"Unsupported creature type: {creature}")

        frame = cv2.remap(
            creature_bgra,
            remap_x,
            remap_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        frames.append(frame)

    return frames


def compose_background(frame_rgba: np.ndarray, background: str) -> np.ndarray:
    if background == "transparent":
        return frame_rgba

    background_colors = {
        "black": np.array([0, 0, 0], dtype=np.float32),
        "green": np.array([0, 180, 90], dtype=np.float32),
    }
    if background not in background_colors:
        raise ValueError(f"Unsupported background: {background}")

    alpha = frame_rgba[:, :, 3:4].astype(np.float32) / 255.0
    foreground = frame_rgba[:, :, :3].astype(np.float32)
    rgb = foreground * alpha + background_colors[background].reshape(1, 1, 3) * (1.0 - alpha)
    opaque_alpha = np.full(frame_rgba.shape[:2] + (1,), 255, dtype=np.uint8)
    return np.concatenate([rgb.astype(np.uint8), opaque_alpha], axis=2)


def export_gif(frames_bgra: list[np.ndarray], output_path: Path, fps: int = 15, background: str = "transparent") -> None:
    if fps <= 0:
        raise ValueError("fps must be positive.")
    if not frames_bgra:
        raise ValueError("At least one frame is required to export a GIF.")

    gif_frames = []
    for frame in frames_bgra:
        frame_rgba = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
        gif_frames.append(compose_background(frame_rgba, background))

    ensure_directory(output_path.parent)
    imageio.mimsave(
        str(output_path),
        gif_frames,
        format="GIF",
        duration=1.0 / fps,
        loop=0,
        disposal=2,
    )


def run_pipeline(
    input_path: Path,
    creature: str,
    outputs_dir: Path,
    frame_count: int = 30,
    fps: int = 15,
    padding: int = 20,
    background: str = "transparent",
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = outputs_dir.resolve()
    ensure_directory(outputs_dir)

    warped_path = outputs_dir / "1_warped.png"
    segmented_path = outputs_dir / "2_segmented.png"
    gif_path = outputs_dir / "3_final_animation.gif"
    manifest_path = outputs_dir / "manifest.json"

    warped = detect_and_warp(input_path, warped_path)
    requested_creature = creature
    auto_detection: dict[str, Any] | None = None
    if creature == "auto":
        creature, auto_detection = detect_creature_from_warped(warped, project_root)

    creature_bgra, segmentation_info = remove_background(
        warped_bgr=warped,
        creature=creature,
        project_root=project_root,
        outputs_dir=outputs_dir,
        padding=padding,
    )

    frames = generate_animation_frames(
        creature_bgra,
        creature=creature,
        frame_count=frame_count,
    )
    export_gif(frames, gif_path, fps=fps, background=background)

    assets = {
        "warped": str(warped_path),
        "segmented": str(segmented_path),
        "animation": str(gif_path),
    }
    optional_assets = {
        "template_mask": outputs_dir / "2a_template_mask.png",
        "grabcut_mask": outputs_dir / "2b_grabcut_mask.png",
        "registered_template": outputs_dir / "2a_registered_template.png",
        "registered_silhouette": outputs_dir / "2b_registered_silhouette.png",
    }
    for key, path in optional_assets.items():
        if path.exists():
            assets[key] = str(path)

    manifest = {
        "pipeline_version": "streamlit_v8_monolith",
        "input_image": str(input_path),
        "requested_creature": requested_creature,
        "creature": creature,
        "frames": frame_count,
        "fps": fps,
        "background": background,
        "assets": assets,
        "auto_detection": auto_detection,
        "segmentation": segmentation_info,
        "notes": [
            "Creature type is auto-detected when requested_creature is 'auto'.",
            "Fish and ray use template-guided GrabCut.",
            "Octopus uses ECC-registered silhouette cutout.",
        ],
    }
    write_json(manifest_path, manifest)

    result: dict[str, Any] = {
        "warped": warped_path,
        "segmented": segmented_path,
        "animation": gif_path,
        "manifest": manifest_path,
        "creature": creature,
        "requested_creature": requested_creature,
        "auto_detection": auto_detection,
        "segmentation": segmentation_info,
    }
    for key, path in optional_assets.items():
        if path.exists():
            result[key] = path
    return result


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Final self-contained Sketch Factory pipeline for the Streamlit V8 demo."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to the input photo.")
    parser.add_argument("--inputs-dir", type=Path, default=project_root / "inputs", help="Directory containing raw inputs.")
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=project_root / "outputs",
        help="Directory where intermediate and final outputs will be written.",
    )
    parser.add_argument("--frames", type=int, default=30, help="Number of animation frames to generate.")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second for the exported GIF.")
    parser.add_argument("--padding", type=int, default=20, help="Padding in pixels around the segmented creature crop.")
    parser.add_argument(
        "--creature",
        type=str,
        default="auto",
        choices=("auto", "fish", "ray", "octopus"),
        help="Creature type used for template routing and animation behavior. Default is auto-detect.",
    )
    parser.add_argument(
        "--background",
        type=str,
        default="transparent",
        choices=("transparent", "black", "green"),
        help="Background used for the GIF export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input, args.inputs_dir.resolve(), creature=args.creature)
    result = run_pipeline(
        input_path=input_path,
        creature=args.creature,
        outputs_dir=args.outputs_dir,
        frame_count=args.frames,
        fps=args.fps,
        padding=args.padding,
        background=args.background,
    )

    print(f"Input image: {input_path}")
    print(f"Requested creature type: {args.creature}")
    print(f"Resolved creature type: {result['creature']}")
    print(f"Warped image saved to: {result['warped']}")
    if "template_mask" in result:
        print(f"Template mask saved to: {result['template_mask']}")
    if "grabcut_mask" in result:
        print(f"GrabCut mask saved to: {result['grabcut_mask']}")
    if "registered_template" in result:
        print(f"Registered template saved to: {result['registered_template']}")
    if "registered_silhouette" in result:
        print(f"Registered silhouette saved to: {result['registered_silhouette']}")
    print(f"Segmented image saved to: {result['segmented']}")
    print(f"Animated GIF saved to: {result['animation']}")
    print(f"Manifest saved to: {result['manifest']}")
    print(f"Segmentation mode: {result['segmentation']['segmentation_mode']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Pipeline failed: {exc}") from exc
