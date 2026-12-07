import cv2
import numpy as np
import json
from pathlib import Path

DATA_DIR = Path("data/TestCase1")
OUTPUT_DIR = Path("outputs/component_masks")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load JSON
with open(DATA_DIR / "0000.json", "r") as file:
    data = json.load(file)

parts = data["Mask_00_00.bmp"]

# Load mask
mask = cv2.imread(
    str(DATA_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if mask is None:
    raise ValueError("Unable to load mask")

# The CAD export stores stencil IDs in the red channel.
# OpenCV loads color channels in BGR(A) order.
if mask.ndim == 3:
    mask = mask[:, :, 2]

print("\nMask shape:", mask.shape)

visible_count = 0
unavailable_count = 0

# Extract individual components
for part in parts:

    name = part["Name"]
    stencil = part["StencilValue"]

    component_mask = (mask == stencil).astype(np.uint8) * 255

    pixel_count = np.count_nonzero(component_mask)

    if pixel_count == 0:
        print(f"ID {stencil}: {name} - NOT VISIBLE IN CAD MASK")
        unavailable_count += 1
        continue

    visible_count += 1

    output_path = OUTPUT_DIR / f"{stencil:02d}_{name}.png"

    cv2.imwrite(str(output_path), component_mask)

    print(f"ID {stencil}: {name} - {pixel_count} pixels")

print("\n----- EXTRACTION SUMMARY -----")
print("Total components:", len(parts))
print("Visible components:", visible_count)
print("Unavailable components:", unavailable_count)