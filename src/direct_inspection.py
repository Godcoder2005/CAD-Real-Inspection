
import cv2
import numpy as np
import json
from collections import Counter
from pathlib import Path


DATA_DIR = Path("data/TestCase2")
OUTPUT_DIR = Path("outputs/direct_inspection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# Step 1: Load images
# ---------------------------------------

real = cv2.imread(str(DATA_DIR / "BG_00.png"))

cad = cv2.imread(str(DATA_DIR / "FG_00.png"))

mask = cv2.imread(
    str(DATA_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if real is None or cad is None or mask is None:
    raise FileNotFoundError(
        "Could not load Test Case 2 images"
    )

with open(DATA_DIR / "0000.json", "r") as file:
    mapping = json.load(file)

components = next(iter(mapping.values()))

# Extract stencil IDs from red channel
mask = mask[:, :, 2]

height, width = real.shape[:2]

# Match image dimensions
cad = cv2.resize(cad, (width, height))

mask = cv2.resize(
    mask,
    (width, height),
    interpolation=cv2.INTER_NEAREST
)

print("Real shape:", real.shape)
print("CAD shape:", cad.shape)
print("Mask shape:", mask.shape)
print("Total components:", len(components))


# ---------------------------------------
# Step 2: Extract geometric features
# ---------------------------------------

def extract_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(blurred, 30, 100)

    gx = cv2.Sobel(
        blurred, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        blurred, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = cv2.magnitude(gx, gy)

    return gray, edges, gradient


def calculate_edge_distance(edges):
    non_edges = (edges == 0).astype(np.uint8)
    return cv2.distanceTransform(non_edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


cad_gray, cad_edges, cad_gradient = (
    extract_features(cad)
)

real_gray, real_edges, real_gradient = (
    extract_features(real)
)
real_distance = calculate_edge_distance(real_edges)
BOUNDARY_TOLERANCE = max(3, round(min(height, width) * 0.007))
print("Boundary tolerance:", BOUNDARY_TOLERANCE, "pixels")

expanded_cad_edges = cv2.dilate(
    (cad_edges > 0).astype(np.uint8), np.ones((5, 5), np.uint8)
).astype(bool)


# Save edge maps for visual inspection
cv2.imwrite(
    str(OUTPUT_DIR / "cad_edges.png"),
    cad_edges
)

cv2.imwrite(
    str(OUTPUT_DIR / "real_edges.png"),
    real_edges
)


# ---------------------------------------
# Step 3: Component-wise feature analysis
# ---------------------------------------

def get_dominant_region(region):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        region.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return region, 0, 0.0

    # Ignore the background label.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + np.argmax(areas)
    retention = int(areas.max()) / np.count_nonzero(region)
    return labels == largest_label, count - 1, retention


def classify_component(
    name, area, gradient, edge_density, intensity_std,
    width, height, mask_retention
):
    if area < 500:
        return "UNCERTAIN", "Insufficient visible component area"

    # Apply the experimental thresholds to compact bolt-head regions.
    if "bolt" in name.lower():
        aspect_ratio = width / max(height, 1)
        fill_ratio = area / max(width * height, 1)
        if (
            0.65 <= aspect_ratio <= 1.50
            and fill_ratio >= 0.45
            and mask_retention >= 0.90
        ):
            absent_votes = sum([
                gradient <= 18, edge_density <= 0.045, intensity_std <= 18
            ])
            present_votes = sum([
                gradient >= 25, edge_density >= 0.055, intensity_std >= 25
            ])
            if absent_votes == 3:
                return "ABSENT", "Low edge, gradient and intensity evidence"
            if present_votes == 3:
                return "PRESENT", "Strong visual structure detected"
            return "UNCERTAIN", "Conflicting visual features"

    return "UNCERTAIN", "Component requires additional geometric verification"


def calculate_boundary_features(region, expanded_cad_edges, real_distance, tolerance):
    binary = region.astype(np.uint8)
    eroded = cv2.erode(binary, np.ones((3, 3), np.uint8))
    valid_boundary = ((binary - eroded) > 0) & expanded_cad_edges
    boundary_pixels = int(np.count_nonzero(valid_boundary))
    if boundary_pixels < 30:
        return {
            "boundary_score": None,
            "mean_edge_distance": None,
            "boundary_pixels": boundary_pixels
        }

    distances = real_distance[valid_boundary]
    matched_pixels = np.count_nonzero(distances <= tolerance)
    return {
        "boundary_score": round(matched_pixels / boundary_pixels, 4),
        "mean_edge_distance": round(float(np.mean(distances)), 4),
        "boundary_pixels": boundary_pixels
    }


def verify_component_boundary(
    name, area, mask_retention, boundary_features, current_status, current_reason
):
    if current_status != "UNCERTAIN":
        return current_status, current_reason

    score = boundary_features["boundary_score"]
    if (
        score is None
        or area < 500
        or boundary_features["boundary_pixels"] < 100
        or mask_retention < 0.90
    ):
        return current_status, current_reason

    name_lower = name.lower()
    if any(term in name_lower for term in ("box", "cover", "plate")):
        if score >= 0.65:
            return "PRESENT", "Strong structural boundary agreement"
    elif "bolt" in name_lower and score >= 0.80:
        return "PRESENT", "Strong bolt boundary agreement"

    return current_status, current_reason


COLORS = {
    "PRESENT": (0, 255, 0),
    "ABSENT": (0, 0, 255),
    "UNCERTAIN": (0, 255, 255),
    "NOT_INSPECTABLE": (128, 128, 128)
}

overlay = real.copy()
real_overlay = real.copy()
cad_overlay = cad.copy()
results = []

for component in components:

    stencil = component["StencilValue"]
    name = component["Name"]

    original_region = mask == stencil
    original_area = int(np.count_nonzero(original_region))
    if original_area == 0:

        results.append({
            "stencil": stencil,
            "name": name,
            "status": "NOT_INSPECTABLE"
        })

        continue

    dominant_region, connected_count, mask_retention = get_dominant_region(
        original_region
    )
    region = original_region
    # Only remove minor disconnected fragments from bolt masks.
    if "bolt" in name.lower() and mask_retention >= 0.90:
        region = dominant_region
    area = int(np.count_nonzero(region))
    binary_mask = region.astype(np.uint8)

    x, y, w, h = cv2.boundingRect(binary_mask)

    # Include nearby edges to tolerate
    # small CAD-to-real alignment differences
    expanded_mask = cv2.dilate(
        binary_mask,
        np.ones((9, 9), np.uint8)
    ).astype(bool)

    cad_edge_count = int(
        np.count_nonzero(
            (cad_edges > 0) & expanded_mask
        )
    )

    real_edge_count = int(
        np.count_nonzero(
            (real_edges > 0) & expanded_mask
        )
    )

    expanded_area = int(
        np.count_nonzero(expanded_mask)
    )

    cad_edge_density = (
        cad_edge_count / expanded_area
    )

    real_edge_density = (
        real_edge_count / expanded_area
    )

    cad_strength = float(
        np.mean(cad_gradient[region])
    )

    real_strength = float(
        np.mean(real_gradient[region])
    )

    real_intensity_std = float(
        np.std(real_gray[region])
    )

    status, reason = classify_component(
        name, area, real_strength, real_edge_density, real_intensity_std,
        w, h, mask_retention
    )

    boundary_features = calculate_boundary_features(
        region, expanded_cad_edges, real_distance, BOUNDARY_TOLERANCE
    )
    status, reason = verify_component_boundary(
        name, area, mask_retention, boundary_features, status, reason
    )

    color = COLORS[status]
    if status in ("PRESENT", "ABSENT"):
        for source, image in [(real, real_overlay), (cad, cad_overlay)]:
            image[region] = (
                0.65 * source[region] + 0.35 * np.array(color)
            ).astype(np.uint8)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
            cv2.putText(
                image, f"ID {stencil}: {status}", (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
    elif status == "UNCERTAIN":
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        visible_contours = [
            contour for contour in contours if cv2.contourArea(contour) >= 100
        ]
        for image in (real_overlay, cad_overlay):
            cv2.drawContours(image, visible_contours, -1, color, 2)

    result = {
        "stencil": stencil,
        "name": name,
        "area": area,
        "bbox": [x, y, w, h],
        "cad_edge_density": round(
            cad_edge_density, 4
        ),
        "real_edge_density": round(
            real_edge_density, 4
        ),
        "cad_gradient": round(
            cad_strength, 4
        ),
        "real_gradient": round(
            real_strength, 4
        ),
        "real_intensity_std": round(
            real_intensity_std, 4
        ),
        "status": status,
        "reason": reason,
        "connected_regions": connected_count,
        "original_area": original_area,
        "mask_retention": round(mask_retention, 4),
        **boundary_features
    }

    results.append(result)

    print(
        f"ID {stencil:02d} | "
        f"{name} | "
        f"Gradient: {real_strength:.2f} | "
        f"Edges: {real_edge_density:.4f} | "
        f"STD: {real_intensity_std:.2f} | "
        f"Retention: {mask_retention:.4f} | "
        f"Boundary: {boundary_features['boundary_score']} | "
        f"{status}"
    )

    # Save component crops
    if area >= 500:

        padding = max(15, int(max(w, h) * 0.15))

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)

        cad_crop = cad[y1:y2, x1:x2]
        real_crop = real[y1:y2, x1:x2]

        comparison = np.hstack(
            [cad_crop, real_crop]
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR /
                f"component_{stencil:02d}.png"
            ),
            comparison
        )

        cv2.rectangle(
            overlay,
            (x, y),
            (x + w, y + h),
            (0, 255, 255),
            2
        )

        cv2.putText(
            overlay,
            f"ID {stencil}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


# ---------------------------------------
# Step 4: Save results
# ---------------------------------------

cv2.imwrite(
    str(OUTPUT_DIR / "localization.png"),
    overlay
)

with open(
    OUTPUT_DIR / "features.json", "w"
) as file:

    json.dump(results, file, indent=4)

print("\nDirect inspection feature extraction completed.")

cv2.imwrite(str(OUTPUT_DIR / "real_inspection.png"), real_overlay)
cv2.imwrite(str(OUTPUT_DIR / "cad_inspection.png"), cad_overlay)

summary = Counter(result["status"] for result in results)
print("\nInspection summary:")
for status, count in summary.items():
    print(f"{status}: {count}")
