
import cv2
import numpy as np
import json
from pathlib import Path

DATA_DIR = Path("data/TestCase1")
OUTPUT_DIR = Path("outputs/change_detection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PIXEL_THRESHOLD = 10
CHANGE_THRESHOLD = 0.30

# Load reference photograph
reference = cv2.imread(
    str(DATA_DIR / "BG_00.png")
)

# Load segmentation mask
raw_mask = cv2.imread(
    str(DATA_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if reference is None or raw_mask is None:
    raise ValueError("Unable to load reference or mask")

mask = raw_mask[:, :, 2]

if reference.shape[:2] != mask.shape:
    raise ValueError("Reference and mask dimensions differ")

# Load component information
with open(DATA_DIR / "0000.json", "r") as file:
    parts = json.load(file)["Mask_00_00.bmp"]

# Automatically discover test images
test_images = sorted(
    DATA_DIR.glob("BG_00_TestImage*.png")
)

for image_path in test_images:

    print(f"\nInspecting: {image_path.name}")

    test = cv2.imread(str(image_path))

    if test is None:
        raise ValueError(f"Unable to load {image_path}")

    if test.shape != reference.shape:
        raise ValueError("Test and reference dimensions differ")

    # Absolute pixel difference
    difference = cv2.absdiff(reference, test)

    # Maximum difference across BGR channels
    difference_map = np.max(difference, axis=2)

    # Identify changed pixels
    changed_pixels = difference_map > PIXEL_THRESHOLD

    results = []

    for part in parts:

        name = part["Name"]
        stencil = part["StencilValue"]

        region = mask == stencil

        total_pixels = int(np.count_nonzero(region))

        if total_pixels == 0:

            results.append({
                "name": name,
                "stencil_id": stencil,
                "change_score": None,
                "status": "NOT_INSPECTABLE"
            })

            continue

        changed_count = int(
            np.count_nonzero(changed_pixels & region)
        )

        change_score = changed_count / total_pixels

        if change_score >= CHANGE_THRESHOLD:
            status = "CHANGED"
        else:
            status = "NO_SIGNIFICANT_CHANGE"

        results.append({
            "name": name,
            "stencil_id": stencil,
            "pixel_area": total_pixels,
            "changed_pixels": changed_count,
            "change_score": round(change_score, 4),
            "status": status
        })

        if status == "CHANGED":
            print(
                f"ID {stencil}: {name} | "
                f"Change: {change_score * 100:.2f}%"
            )

    # Save change detection report
    with open(
        OUTPUT_DIR / f"{image_path.stem}_report.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    # Generate difference heatmap
    heatmap = cv2.applyColorMap(
        difference_map,
        cv2.COLORMAP_JET
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_path.stem}_heatmap.png"),
        heatmap
    )

print("\nChange detection completed.")
