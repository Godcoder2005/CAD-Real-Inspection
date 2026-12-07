import cv2
import numpy as np
import json
from pathlib import Path
from collections import Counter
from skimage.metrics import structural_similarity

DATA_DIR = Path("data/TestCase1")
OUTPUT_DIR = Path("outputs/presence_detection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Experimental thresholds
PIXEL_THRESHOLD = 10
UNCHANGED_THRESHOLD = 0.05
CHANGE_THRESHOLD = 0.30
MIN_VISIBLE_AREA = 100
MIN_COMPONENT_AREA = 500
ABSENT_THRESHOLD = 0.20
PRESENT_THRESHOLD = 0.75
HIGH_CHANGE_THRESHOLD = 0.70
STRUCTURAL_LOSS_THRESHOLD = 0.60
EDGE_LOSS_THRESHOLD = 0.05
SSIM_LOSS_THRESHOLD = 0.65
MIN_REFERENCE_EDGES = 30

# Load images
reference = cv2.imread(str(DATA_DIR / "BG_00.png"))
cad = cv2.imread(str(DATA_DIR / "FG_00.png"))

raw_mask = cv2.imread(
    str(DATA_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if any(img is None for img in [reference, cad, raw_mask]):
    raise ValueError("Unable to load dataset")

mask = raw_mask[:, :, 2]

if reference.shape[:2] != mask.shape:
    raise ValueError("Reference and mask dimensions differ")

if cad.shape[:2] != mask.shape:
    raise ValueError("CAD and mask dimensions differ")

with open(DATA_DIR / "0000.json", "r") as file:
    parts = json.load(file)["Mask_00_00.bmp"]


# Calculate Sobel gradient magnitude
def calculate_gradient(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    return cv2.magnitude(gx, gy)


def calculate_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blurred, 50, 150)


def calculate_component_ssim(reference, test, region):
    binary_mask = region.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(binary_mask)

    # SSIM requires a sufficiently large window.
    if w < 7 or h < 7:
        return None

    ref_crop = reference[y:y+h, x:x+w]
    test_crop = test[y:y+h, x:x+w]
    local_mask = region[y:y+h, x:x+w]
    ref_gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_crop, cv2.COLOR_BGR2GRAY)

    _, ssim_map = structural_similarity(
        ref_gray, test_gray, data_range=255, win_size=7, full=True
    )

    # Use only windows fully inside the component.
    valid_mask = cv2.erode(
        local_mask.astype(np.uint8),
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    ).astype(bool)
    if not valid_mask.any():
        return None

    return float(np.mean(ssim_map[valid_mask]))


reference_gradient = calculate_gradient(reference)
reference_edges = calculate_edges(reference) > 0

# OpenCV uses BGR colours
COLORS = {
    "PRESENT": (0, 255, 0),
    "ABSENT": (0, 0, 255),
    "LIKELY_ABSENT": (0, 128, 255),
    "PRESENT_MODIFIED": (0, 255, 0),
    "UNCERTAIN": (0, 255, 255),
    "NOT_INSPECTABLE": (128, 128, 128)
}

test_images = sorted(
    DATA_DIR.glob("BG_00_TestImage*.png")
)

if not test_images:
    raise ValueError("No test images found")

for image_path in test_images:

    print(f"\nInspecting: {image_path.name}")

    test = cv2.imread(str(image_path))

    if test is None or test.shape != reference.shape:
        raise ValueError(f"Invalid test image: {image_path}")

    test_gradient = calculate_gradient(test)
    test_edges = calculate_edges(test)
    # Allow a small tolerance for edge displacement
    dilated_test_edges = cv2.dilate(
        test_edges,
        np.ones((5, 5), np.uint8),
        iterations=1
    ) > 0

    difference = cv2.absdiff(reference, test)

    difference_map = np.max(difference, axis=2)

    changed_pixels = difference_map > PIXEL_THRESHOLD

    cad_overlay = cad.copy()
    real_overlay = test.copy()

    results = []

    for part in parts:

        name = part["Name"]
        stencil = part["StencilValue"]

        region = mask == stencil
        area = int(np.count_nonzero(region))

        result = {
            "name": name,
            "stencil_id": stencil,
            "pixel_area": area,
            "change_score": None,
            "gradient_ratio": None
        }

        # Components unavailable in CAD
        if area == 0:

            result["status"] = "NOT_INSPECTABLE"
            result["reason"] = "No visible CAD pixels"

            results.append(result)
            continue

        # Calculate change score
        changed_count = np.count_nonzero(
            changed_pixels & region
        )

        change_score = float(changed_count / area)

        result["change_score"] = round(change_score, 4)

        # Adaptive mask erosion
        binary_mask = region.astype(np.uint8)

        eroded_mask = cv2.erode(
            binary_mask,
            np.ones((3, 3), np.uint8),
            iterations=1
        ).astype(bool)
        eroded_area = int(np.count_nonzero(eroded_mask))
        retention = eroded_area / area

        # Preserve thin or partially visible components
        if retention < 0.30:
            inner_mask = region
            mask_method = "ORIGINAL"
        else:
            inner_mask = eroded_mask
            mask_method = "ERODED"

        result["mask_method"] = mask_method
        result["erosion_retention"] = round(retention, 4)

        # Compare reference edges within the original component region.
        component_edges = reference_edges & region
        total_edges = int(np.count_nonzero(component_edges))
        matched_edges = int(np.count_nonzero(component_edges & dilated_test_edges))
        result["reference_edge_count"] = total_edges
        edge_retention = matched_edges / total_edges if total_edges else None
        result["edge_retention"] = (
            round(edge_retention, 4) if edge_retention is not None else None
        )

        ssim_score = calculate_component_ssim(reference, test, region)
        result["ssim_score"] = (
            round(ssim_score, 4) if ssim_score is not None else None
        )

        # Calculate structural evidence
        has_inner_pixels = inner_mask.any()
        if has_inner_pixels:
            ref_strength = float(np.mean(reference_gradient[inner_mask]))
            test_strength = float(np.mean(test_gradient[inner_mask]))
            ratio = test_strength / max(ref_strength, 1e-6)
            result["gradient_ratio"] = round(ratio, 4)
            result["reference_gradient"] = round(ref_strength, 4)
            result["test_gradient"] = round(test_strength, 4)
        else:
            ref_strength = 0
            test_strength = 0
            ratio = 0

        # Stage 1: Insufficient visible area
        if area < MIN_VISIBLE_AREA:
            status = "UNCERTAIN"
            reason = "Insufficient visible pixels"
        # Stage 2: Almost unchanged component
        elif change_score < UNCHANGED_THRESHOLD and ref_strength >= 5:
            status = "PRESENT"
            reason = "Reference structure remains unchanged"
        # Stage 3: Small changed components
        elif area < MIN_COMPONENT_AREA:
            status = "UNCERTAIN"
            reason = "Insufficient area for reliable verification"
        # Stage 4: Low appearance change
        elif change_score < CHANGE_THRESHOLD:
            status = "PRESENT"
            reason = "Similar to reference photograph"
        # Stage 5: Weak reference evidence
        elif ref_strength < 5:
            status = "UNCERTAIN"
            reason = "Weak reference structure"
        # Stage 6: Strong evidence of absence
        elif ratio < ABSENT_THRESHOLD:
            status = "ABSENT"
            reason = "Significant loss of visual structure"
        # Stage 7: Modified but likely present
        elif ratio >= PRESENT_THRESHOLD:
            status = "PRESENT_MODIFIED"
            reason = "Visual structure remains despite changes"
        # Stage 8: Multi-feature structural loss
        elif (
            change_score >= HIGH_CHANGE_THRESHOLD
            and ratio < STRUCTURAL_LOSS_THRESHOLD
            and total_edges >= MIN_REFERENCE_EDGES
            and edge_retention is not None
            and edge_retention < EDGE_LOSS_THRESHOLD
            and ssim_score is not None
            and ssim_score < SSIM_LOSS_THRESHOLD
        ):
            status = "LIKELY_ABSENT"
            reason = "Combined evidence of structural loss"
        # Stage 9: Ambiguous evidence
        else:
            status = "UNCERTAIN"
            reason = "Conflicting or insufficient visual evidence"

        result["status"] = status
        result["reason"] = reason

        results.append(result)

        # Highlight component regions
        color = COLORS[status]

        cad_overlay[region] = color
        real_overlay[region] = color

        print(
            f"ID {stencil:02d} | "
            f"Change: {change_score * 100:.2f}% | "
            f"Gradient: {result['gradient_ratio']} | "
            f"Edge: {result['edge_retention']} | "
            f"SSIM: {result['ssim_score']} | "
            f"{status}"
        )

    # Blend highlighted regions
    cad_result = cv2.addWeighted(
        cad, 0.65, cad_overlay, 0.35, 0
    )

    real_result = cv2.addWeighted(
        test, 0.65, real_overlay, 0.35, 0
    )

    # Label absent, likely absent, and modified components
    for result in results:

        status = result["status"]

        if status not in ["ABSENT", "LIKELY_ABSENT", "PRESENT_MODIFIED"]:
            continue

        region = (
            mask == result["stencil_id"]
        ).astype(np.uint8)

        x, y, w, h = cv2.boundingRect(region)

        color = COLORS[status]

        for image in [cad_result, real_result]:

            cv2.rectangle(
                image,
                (x, y),
                (x + w - 1, y + h - 1),
                color,
                4
            )

            cv2.putText(
                image,
                f"ID {result['stencil_id']}: {status}",
                (x, max(y - 15, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                3
            )

    # Generate summary
    summary = dict(
        Counter(item["status"] for item in results)
    )

    report = {
        "image": image_path.name,
        "total_components": len(parts),
        "summary": summary,
        "components": results
    }

    # Save outputs
    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_path.stem}_CAD.png"),
        cad_result
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_path.stem}_Real.png"),
        real_result
    )

    with open(
        OUTPUT_DIR / f"{image_path.stem}_report.json",
        "w"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nInspection summary:")

    for status, count in summary.items():
        print(f"{status}: {count}")

print("\nPresence detection completed.")
