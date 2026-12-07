
import cv2
import numpy as np
import json
from pathlib import Path

DATA_DIR = Path("data/TestCase1")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load images
cad = cv2.imread(str(DATA_DIR / "FG_00.png"))
reference = cv2.imread(str(DATA_DIR / "BG_00.png"))

raw_mask = cv2.imread(
    str(DATA_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if any(img is None for img in [cad, reference, raw_mask]):
    raise ValueError("Unable to load dataset images")

# Extract stencil IDs from red channel
mask = raw_mask[:, :, 2]

# Validate dimensions
if cad.shape[:2] != mask.shape:
    raise ValueError("CAD and mask dimensions differ")

if reference.shape[:2] != mask.shape:
    raise ValueError("Reference and mask dimensions differ")

# Load component mapping
with open(DATA_DIR / "0000.json", "r") as file:
    data = json.load(file)

parts = data["Mask_00_00.bmp"]

cad_overlay = cad.copy()
real_overlay = reference.copy()

components = []

# Generate reproducible colours
rng = np.random.default_rng(42)

for part in parts:

    name = part["Name"]
    stencil = part["StencilValue"]

    region = mask == stencil

    area = int(np.count_nonzero(region))

    component = {
        "name": name,
        "stencil_id": stencil,
        "pixel_area": area
    }

    if area == 0:
        component["status"] = "NOT_VISIBLE_IN_CAD"
        components.append(component)
        continue

    binary_mask = region.astype(np.uint8) * 255

    # Bounding box
    x, y, w, h = cv2.boundingRect(binary_mask)

    # Centroid
    moments = cv2.moments(binary_mask, binaryImage=True)

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]

    component.update({
        "bounding_box": {
            "x": x,
            "y": y,
            "width": w,
            "height": h
        },
        "centroid": {
            "x": round(cx, 2),
            "y": round(cy, 2)
        },
        "status": "VISIBLE_IN_CAD"
    })

    components.append(component)

    # Unique colour for each component
    color = rng.integers(80, 256, size=3)

    cad_overlay[region] = color
    real_overlay[region] = color

    print(f"ID {stencil}: {name} | Area: {area}")

# Blend original images and coloured masks
cad_result = cv2.addWeighted(
    cad, 0.6, cad_overlay, 0.4, 0
)

real_result = cv2.addWeighted(
    reference, 0.6, real_overlay, 0.4, 0
)

# Save outputs
cv2.imwrite(
    str(OUTPUT_DIR / "cad_overlay.png"),
    cad_result
)

cv2.imwrite(
    str(OUTPUT_DIR / "real_overlay.png"),
    real_result
)

with open(OUTPUT_DIR / "cad_components.json", "w") as file:
    json.dump(components, file, indent=4)

print("\nComponent localization completed.")
print("Total components:", len(components))
print("Results saved in outputs/")
