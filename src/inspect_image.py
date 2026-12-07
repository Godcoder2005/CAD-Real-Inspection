import cv2
import numpy as np
import json
from pathlib import Path


DATA_DIR = Path("data/TestCase1")

for path in DATA_DIR.iterdir():

    print("\nFile:", path.name)

    if path.suffix.lower() in [".png", ".jpeg", ".jpg", ".bmp"]:

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if image is None:
            print("Unable to read image")
            continue

        print("Shape:", image.shape)
        print("Data type:", image.dtype)
        print("Minimum pixel value:", np.min(image))
        print("Maximum pixel value:", np.max(image))

        if "mask" in path.name.lower():
            print("Unique pixel values:", np.unique(image))

    elif path.suffix.lower() == ".json":

        with open(path, "r") as file:
            data = json.load(file)

        print("JSON keys:", list(data.keys()))