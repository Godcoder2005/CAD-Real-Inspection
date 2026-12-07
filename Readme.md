# CAD-to-Real Component Inspection System

**VizExperts — AI Developer Intern Assignment**

**Developed by:** Nukala Akshith Kumar

## 1. Project Overview

The CAD-to-Real Component Inspection System is a computer vision-based solution designed to identify missing and present mechanical components in physical assemblies using CAD models, segmentation masks and real-world photographs.

The system extracts individual component regions from CAD segmentation masks and evaluates their presence in corresponding real images using image processing, structural similarity and geometric analysis.

The implementation focuses on Problem Statement 1 of the assignment.

## 2. Problem Statement

Given a CAD image, a corresponding real-world image, a segmentation mask and a JSON mapping containing component names and stencil values, the objective is to:

- Identify individual mechanical components.
- Determine whether expected components are present or absent.
- Highlight detected present components in CAD and real images.
- Highlight expected locations of missing components.
- Generate structured component-level inspection reports.

## 3. Proposed Solution

The system implements two complementary inspection approaches.

### 3.1 Reference-Based Inspection

Used when a known-good real photograph is available.

The inspection image is compared against the reference photograph using:

- Absolute pixel difference
- Sobel gradient analysis
- Canny edge retention
- Structural Similarity Index (SSIM)
- Component-level decision rules

This approach helps distinguish missing components from components that have undergone visual modifications.

### 3.2 Direct CAD-to-Real Inspection

Used when a separate known-good reference photograph is unavailable.

The system evaluates the expected component regions using:

- Connected Component Analysis
- Gradient magnitude
- Edge density
- Intensity standard deviation
- CAD-to-real boundary matching
- Euclidean distance transform
- Component-specific classification rules

This approach reduces reliance on direct color comparison between rendered CAD models and real photographs.

## 4. System Architecture

```text
CAD Image + Real Image + Mask + JSON
                  |
                  v
        Dataset Preprocessing
                  |
                  v
       Component Mask Extraction
                  |
                  v
        Component Localization
                  |
          +-------+-------+
          |               |
          v               v
   Reference-Based    Direct CAD-to-Real
      Inspection         Inspection
          |               |
          +-------+-------+
                  |
                  v
       Component Classification
                  |
                  v
     Visual Overlays + JSON Reports
```

[View Detailed System Architecture](architecture/system_architecture.md)

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12.0 | Core implementation |
| OpenCV | Image processing and geometric analysis |
| NumPy | Numerical operations and pixel-level analysis |
| Scikit-image | Structural similarity calculation |
| JSON | Component mapping and inspection reports |
| Argparse | Command-line interface |

## 6. Dataset Structure

The project uses two supplied test cases.

### Test Case 1

Contains a reference photograph, CAD image, segmentation mask, JSON component mapping and three inspection photographs.

### Test Case 2

Contains a real photograph, CAD image, segmentation mask and JSON component mapping without a separate known-good reference photograph.

## 7. Technical Methodology

### 7.1 Component Mask Extraction

The segmentation mask encodes individual components using stencil values.

The corresponding JSON file maps each stencil value to a component name.

Boolean masking is used to extract the pixel region belonging to each component.

### 7.2 Component Localization

Bounding boxes are calculated from component masks.

Connected Component Analysis is used to identify disconnected mask regions. Minor disconnected fragments are removed from eligible bolt masks while preserving the dominant component region.

### 7.3 Pixel Change Detection

The change ratio measures the proportion of component pixels that differ significantly from the reference photograph.

```text
Change Ratio = Changed Component Pixels / Total Component Pixels
```

A high change ratio indicates a visual modification but does not necessarily indicate component absence.

### 7.4 Sobel Gradient Analysis

Sobel operators calculate horizontal and vertical intensity gradients.

```text
Gradient Magnitude = sqrt(Gx² + Gy²)
```

Gradient retention measures how much visual structure remains in an inspection image relative to its reference.

### 7.5 Canny Edge Detection

Canny edge detection identifies significant object boundaries and structural details.

Edge retention helps determine whether expected component structures remain visible.

### 7.6 Structural Similarity Index

SSIM evaluates structural similarity between reference and inspection image regions.

It is used alongside pixel changes and gradient measurements rather than as an independent presence classifier.

### 7.7 Boundary Matching

For direct CAD-to-real inspection, expected CAD component boundaries are compared with nearby real-image edges.

A distance transform calculates the distance to the nearest detected real-image edge.

```text
Boundary Score = Matched Boundary Pixels / Evaluated Boundary Pixels
```

A resolution-dependent tolerance accommodates minor alignment differences.

### 7.8 Component Classification

The extracted measurements are combined using rule-based classification.

The possible output statuses are:

| Status | Description |
|---|---|
| PRESENT | Sufficient visual evidence of component presence |
| ABSENT | Strong evidence of component absence |
| PRESENT_MODIFIED | Component appears present but visually modified |
| LIKELY_ABSENT | Evidence suggests absence but is not conclusive |
| UNCERTAIN | Insufficient or conflicting visual evidence |
| NOT_INSPECTABLE | No visible component pixels in the CAD mask |

## 8. Project Structure
```text
CAD-Real-Inspection/
│
├── architecture/
│
├── data/
│   ├── TestCase1/
│   └── TestCase2/
│
├── src/
│   ├── inspect_image.py
│   ├── mask_extraction.py
│   ├── component_localization.py
│   ├── change_detection.py
│   ├── presence_detection.py
│   └── direct_inspection.py
│
├── outputs/
│   ├── change_detection/
│   ├── component_crops/
│   ├── component_masks/
│   ├── direct_inspection/
│   ├── presence_detection/
│   ├── cad_components.json
│   ├── cad_localization.png
│   ├── cad_overlay.png
│   └── real_overlay.png
│
├── main.py
├── requirements.txt
├── .gitignore
└── Readme.md
```
## 9. Installation

Python 3.12.0 was used during development and testing.

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows Git Bash:

```bash
source venv/Scripts/activate
```

For Linux or macOS:

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the supplied dataset inside the corresponding directories under `data/`.

## 10. Execution

Run both inspection modes:

```bash
python main.py
```

Run reference-based inspection:

```bash
python main.py --mode reference
```

Run direct CAD-to-real inspection:

```bash
python main.py --mode direct
```

Display available command-line options:

```bash
python main.py --help
```

## 11. Experimental Results

### Test Case 1 — Reference-Based Inspection

| Classification | Image 1 | Image 2 | Image 3 |
|---|---:|---:|---:|
| Present | 20 | 20 | 23 |
| Present Modified | 0 | 2 | 0 |
| Absent | 2 | 0 | 0 |
| Likely Absent | 0 | 0 | 1 |
| Uncertain | 7 | 7 | 5 |
| Not Inspectable | 3 | 3 | 3 |
| Total | 32 | 32 | 32 |

Key observations:

- Image 1: Components 10 and 24 were classified as absent.
- Image 2: Components 10 and 24 were classified as present but modified.
- Image 3: Component 25 was classified as likely absent.

### Test Case 2 — Direct CAD-to-Real Inspection

| Classification | Component Count |
|---|---:|
| Present | 6 |
| Absent | 2 |
| Uncertain | 14 |
| Not Inspectable | 10 |
| Total | 32 |

Key component detections:

| Component ID | Component | Prediction |
|---|---|---|
| 02 | Side cover-1 | Present |
| 15 | Bolts_M10_5 | Present |
| 19 | Bolts_M10_1 | Present |
| 28 | Bolts_M8_4 | Present |
| 29 | Bolts_M8_3 | Present |
| 30 | Bolts_M8_2 | Absent |
| 31 | Bolts_M8_1 | Absent |
| 32 | Box | Present |

The two missing front-facing bolts were identified using appearance-based measurements, while additional structural components were verified using boundary matching.

### Execution Performance

| Inspection Mode | Observed Execution Time |
|---|---:|
| Reference-Based Inspection | 25.10 seconds |
| Direct CAD-to-Real Inspection | 3.54 seconds |
| Sum of Individual Runs | 28.64 seconds |

A total of 128 component-level inspections were performed across four inspection images.

Execution times are specific to the development environment and may vary depending on hardware and image resolution.

The reported classification counts are experimental outputs, not independently validated accuracy measurements.

## 12. Output Visualization

The system generates annotated CAD images, annotated
real images and structured JSON inspection reports.

### Test Case 1 — Reference-Based Inspection

#### Test Image 1 — Missing Components

Components 10 and 24 are classified as absent.

| CAD Inspection | Real Inspection |
|---|---|
| ![CAD Result](outputs/presence_detection/BG_00_TestImage_CAD.png) | ![Real Result](outputs/presence_detection/BG_00_TestImage_Real.png) |

#### Test Image 2 — Modified Components

Components 10 and 24 are classified as present but
visually modified.

| CAD Inspection | Real Inspection |
|---|---|
| ![CAD Result](outputs/presence_detection/BG_00_TestImage2_CAD.png) | ![Real Result](outputs/presence_detection/BG_00_TestImage2_Real.png) |

#### Test Image 3 — Likely Missing Component

Component 25 is classified as likely absent.

| CAD Inspection | Real Inspection |
|---|---|
| ![CAD Result](outputs/presence_detection/BG_00_TestImage3_CAD.png) | ![Real Result](outputs/presence_detection/BG_00_TestImage3_Real.png) |

### Test Case 2 — Direct CAD-to-Real Inspection

The system identifies two absent front-facing bolts,
two present front-facing bolts, two present side-facing
bolts and two present structural components.

| CAD Inspection | Real Inspection |
|---|---|
| ![CAD Result](outputs/direct_inspection/cad_inspection.png) | ![Real Result](outputs/direct_inspection/real_inspection.png) |

### Structured Inspection Reports

- [Test Image 1 Report](outputs/presence_detection/BG_00_TestImage_report.json)
- [Test Image 2 Report](outputs/presence_detection/BG_00_TestImage2_report.json)
- [Test Image 3 Report](outputs/presence_detection/BG_00_TestImage3_report.json)
- [Direct Inspection Report](outputs/direct_inspection/features.json)

The reports contain component identifiers, extracted
visual features and predicted inspection statuses.


## 13. Advantages

- Does not require training a deep learning model.
- Uses component-level segmentation information.
- Supports inspection with and without a reference photograph.
- Combines appearance-based and geometric measurements.
- Provides interpretable component-level results.
- Generates visual and machine-readable inspection outputs.
- Explicitly reports uncertain predictions.

## 14. Limitations

- The current implementation assumes approximate spatial alignment between CAD and real images.
- Reference-based inspection assumes that the reference photograph contains the expected components.
- Classification thresholds were experimentally calibrated using the supplied datasets.
- Very small, fragmented or occluded component masks may provide insufficient evidence.
- Nearby unrelated edges can influence boundary matching scores.
- The system does not reliably classify every component into a definitive present or absent category.
- Generalization to unseen assemblies has not been independently evaluated.
- The current command-line interface is configured for the supplied test cases.

## 15. Future Improvements

- Automatic CAD-to-real image registration.
- Adaptive classification thresholds.
- Improved handling of fragmented component masks.
- Shape-based component matching.
- Multi-view inspection for occluded components.
- Learning-based component verification.
- Independent evaluation using annotated ground-truth datasets.
- Generalized input configuration for new assemblies.

## 16. Conclusion

The proposed system demonstrates a practical computer vision approach to mechanical assembly inspection using CAD segmentation masks and real-world photographs.

By combining pixel-level comparison, gradient analysis, structural similarity, connected components and geometric boundary matching, the system identifies several missing and present components in the supplied test cases.

The implementation provides an interpretable foundation for automated assembly inspection while explicitly acknowledging cases where the available visual evidence is insufficient for reliable classification.