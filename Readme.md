
# CAD-Real Inspection

> Detecting missing mechanical components using CAD-guided computer vision.

**Author:** Nukala Akshith Kumar  
**Assignment:** VizExperts — AI Developer Intern  
**Selected Problem:** Problem Statement 1

---

## What does this project solve?

A mechanical assembly may look complete at first glance, even when a small bolt, nut or washer is missing.

The objective of this project is to automate that inspection using a CAD representation of the assembly and its corresponding real-world photograph.

Instead of searching the entire image for individual objects, the system uses the supplied CAD segmentation mask to locate the expected position of each component. Computer vision techniques are then applied to those regions to determine whether the components are present.

The implementation produces:

- Component-wise presence and absence predictions.
- Annotated CAD and real-world images.
- JSON reports containing measurements and classification results.
- Uncertain classifications when the available evidence is insufficient.

## Results at a glance

The system was tested on two supplied datasets containing four inspection images.

| Inspection | Present | Modified | Absent | Likely Absent | Uncertain | Not Inspectable |
|---|---:|---:|---:|---:|---:|---:|
| Test Case 1 - Image 1 | 20 | 0 | 2 | 0 | 7 | 3 |
| Test Case 1 - Image 2 | 20 | 2 | 0 | 0 | 7 | 3 |
| Test Case 1 - Image 3 | 23 | 0 | 0 | 1 | 5 | 3 |
| Test Case 2 | 6 | 0 | 2 | 0 | 14 | 10 |

These counts represent the system's predictions rather than independently measured classification accuracy.

### Missing component detection

In the first inspection image, components 10 and 24 were classified as absent.

| CAD visualization | Real-world visualization |
|---|---|
| ![CAD](outputs/presence_detection/BG_00_TestImage_CAD.png) | ![Real](outputs/presence_detection/BG_00_TestImage_Real.png) |

[View component inspection report](outputs/presence_detection/BG_00_TestImage_report.json)

### Distinguishing modification from absence

The second inspection image contains significant changes in the same component regions. However, the remaining visual structure suggests that the components are still present.

| CAD visualization | Real-world visualization |
|---|---|
| ![CAD](outputs/presence_detection/BG_00_TestImage2_CAD.png) | ![Real](outputs/presence_detection/BG_00_TestImage2_Real.png) |

[View component inspection report](outputs/presence_detection/BG_00_TestImage2_report.json)

### Detecting a likely missing component

In the third inspection image, component 25 was classified as likely absent because of substantial appearance changes and loss of expected edges.

| CAD visualization | Real-world visualization |
|---|---|
| ![CAD](outputs/presence_detection/BG_00_TestImage3_CAD.png) | ![Real](outputs/presence_detection/BG_00_TestImage3_Real.png) |

[View component inspection report](outputs/presence_detection/BG_00_TestImage3_report.json)

### Inspection without a reference photograph

Test Case 2 demonstrates direct inspection using the CAD image, segmentation mask and real photograph.

The system identifies two missing front-facing bolts while detecting the remaining front-facing bolts, side-facing bolts and structural components.

| CAD visualization | Real-world visualization |
|---|---|
| ![CAD](outputs/direct_inspection/cad_inspection.png) | ![Real](outputs/direct_inspection/real_inspection.png) |

[View direct inspection report](outputs/direct_inspection/features.json)

---

## Getting started

The project was developed and tested using Python 3.12.0.

### Environment setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows using Git Bash:

```bash
source venv/Scripts/activate
```

For Linux or macOS:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The implementation uses three external libraries:

- OpenCV for image processing and geometric analysis.
- NumPy for numerical and pixel-level operations.
- Scikit-image for structural similarity measurements.

No model training, GPU or external AI API is required.

### Preparing the input data

The original recruitment dataset is not included in the repository.

Download the dataset supplied with the assignment and arrange the files as follows:

```text
data/
├── TestCase1/
│   ├── 0000.json
│   ├── BG_00.png
│   ├── BG_00_TestImage.png
│   ├── BG_00_TestImage2.png
│   ├── BG_00_TestImage3.png
│   ├── FG_00.png
│   └── Mask_00_00.bmp
│
└── TestCase2/
    ├── 0000.json
    ├── BG_00.png
    ├── FG_00.png
    └── Mask_00_00.bmp
```

### Running the inspection

Execute both inspection pipelines:

```bash
python main.py
```

Execute only the reference-based pipeline:

```bash
python main.py --mode reference
```

Execute only the direct inspection pipeline:

```bash
python main.py --mode direct
```

For available command-line options:

```bash
python main.py --help
```

The generated results are saved inside the `outputs/` directory.

---

## How the solution works

### 1. Extracting components from the CAD mask

The segmentation mask contains stencil values that identify individual components.

The JSON mapping associates these values with mechanical component names.

During dataset analysis, the component identifiers were found in the red channel of the supplied mask. Since OpenCV loads color images in BGR order, the required channel is extracted using:

```python
mask = mask_image[:, :, 2]
```

A component-specific region can then be obtained using Boolean masking:

```python
region = mask == stencil_value
```

This provides the expected pixel location of each component without requiring a separate object detection model.

Bounding boxes and component areas are subsequently calculated from these regions.

### 2. Selecting the inspection approach

The two datasets provide different types of visual information.

Test Case 1 contains a reference photograph, making real-to-real comparison possible.

Test Case 2 does not contain a separate reference photograph. Direct comparison between CAD colors and real-image colors would be unreliable because of differences in material appearance, lighting and rendering.

For this reason, two complementary inspection pipelines were implemented.

```mermaid
flowchart TD
    A[CAD Mask and Component Mapping] --> B[Extract Component Regions]
    B --> C{Reference Available?}

    C -->|Yes| D[Reference Image Comparison]
    C -->|No| E[Direct Visual Inspection]

    D --> F[Pixel Changes]
    D --> G[Gradient and Edge Retention]
    D --> H[Structural Similarity]

    E --> I[Mask Cleaning]
    E --> J[Appearance Features]
    E --> K[Boundary Matching]

    F --> L[Component Decision Rules]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L

    L --> M[Annotated Images]
    L --> N[JSON Reports]
```

[Detailed system architecture](architecture/system_architecture.md)

### 3. Reference-based inspection

The reference photograph and inspection photograph are compared within each expected component region.

The first measurement is the proportion of pixels that have changed:

```text
Change Ratio = Changed Pixels / Component Pixels
```

However, pixel differences alone cannot distinguish between a missing component and a component that has been rotated or visually modified.

Additional measurements are therefore extracted:

| Measurement | Information provided |
|---|---|
| Absolute pixel difference | Extent of appearance change |
| Sobel gradient retention | Remaining intensity structure |
| Canny edge retention | Preservation of expected edges |
| SSIM | Structural similarity between image regions |

Sobel gradient magnitude is calculated as:

```text
Gradient Magnitude = sqrt(Gx² + Gy²)
```

The combined measurements are evaluated using rule-based classification.

### 4. Direct CAD-to-real inspection

The direct inspection pipeline uses appearance and geometric evidence instead of relying on a known-good photograph.

#### Mask refinement

Some component masks contain small disconnected pixel regions that produce inaccurate bounding boxes.

Connected Component Analysis identifies the individual regions.

For eligible bolt masks, the largest connected region is retained when it represents at least 90% of the original component pixels.

```text
Mask Retention = Largest Connected Region Area
                 / Original Component Area
```

This prevents minor disconnected fragments from unnecessarily expanding component bounding boxes.

#### Appearance analysis

The following features are extracted from the real photograph:

- Mean gradient magnitude.
- Edge density.
- Intensity standard deviation.

These measurements help distinguish textured bolt heads from relatively smooth empty regions.

#### Geometric verification

Smooth structural components cannot always be verified using texture measurements.

To address this, expected CAD boundaries are compared with nearby real-image edges using a Euclidean distance transform.

```text
Boundary Score = Matched Boundary Pixels
                 / Evaluated Boundary Pixels
```

A resolution-dependent tolerance allows small differences between the expected and observed component boundaries.

Boundary matching is used as additional evidence rather than automatically overriding existing confident classifications.

---

## Engineering observations

### Pixel change is not equivalent to component absence

The following measurements were obtained for component 24 in two different inspection images:

| Feature | Test Image 1 | Test Image 2 |
|---|---:|---:|
| Changed pixels | 95.95% | 81.95% |
| Gradient retention | 0.0072 | 1.0607 |
| Edge retention | 0.0014 | 0.1274 |
| Prediction | ABSENT | PRESENT_MODIFIED |

Both regions exhibit substantial pixel changes.

However, the first image shows almost complete loss of gradient structure, while the second retains substantial visual information.

This demonstrates why the system combines multiple features instead of using a single pixel difference threshold.

### Connected components improve localization

For Test Case 2, minor disconnected mask fragments initially produced oversized bounding boxes around certain bolts.

After connected component refinement:

| Component | Dominant Region Retention |
|---|---:|
| Bolts_M8_4 | 99.69% |
| Bolts_M8_3 | 99.68% |

Removing the small disconnected regions improved localization while preserving nearly all expected component pixels.

### Boundary matching improves structural inspection

Before geometric verification, the direct inspection pipeline confidently classified four components.

After introducing boundary matching:

| Classification | Before | After |
|---|---:|---:|
| Present | 2 | 6 |
| Absent | 2 | 2 |
| Uncertain | 18 | 14 |
| Not inspectable | 10 | 10 |

The additional present predictions were obtained for the box, side cover and two side-facing bolts.

### Boundary similarity alone is insufficient

Component 30 in Test Case 2 received a boundary matching score of 72.44%, despite being classified as absent.

An empty bolt hole can still generate edges near the expected component boundary.

The appearance-based classifier was therefore preserved instead of allowing boundary similarity to override the absence prediction.

---

## Understanding the inspection report

Each component receives one of the following statuses:

| Status | Interpretation |
|---|---|
| PRESENT | Visual evidence supports component presence |
| ABSENT | Visual evidence supports component absence |
| PRESENT_MODIFIED | Component appears present with altered appearance |
| LIKELY_ABSENT | Absence is suspected but not conclusively established |
| UNCERTAIN | Available evidence is insufficient or conflicting |
| NOT_INSPECTABLE | No visible component pixels are available in the mask |

The system deliberately retains uncertain classifications instead of forcing unreliable binary decisions.

---

## Repository layout

```text
CAD-Real-Inspection/
│
├── architecture/
│   └── system_architecture.md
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
│   ├── presence_detection/
│   ├── direct_inspection/
│   └── cad_components.json
│
├── main.py
├── requirements.txt
├── .gitignore
└── Readme.md
```

### Source file responsibilities

| File | Responsibility |
|---|---|
| `inspect_image.py` | Initial dataset and image analysis |
| `mask_extraction.py` | Component-specific mask generation |
| `component_localization.py` | Bounding boxes and spatial localization |
| `change_detection.py` | Intermediate pixel change analysis |
| `presence_detection.py` | Reference-based classification |
| `direct_inspection.py` | Direct appearance and boundary analysis |
| `main.py` | Unified execution interface |

Intermediate masks, component crops and debugging visualizations are generated during development but are excluded from the final submission package.

---

## Runtime measurements

The following execution times were observed during local testing:

| Pipeline | Execution Time |
|---|---:|
| Reference-based inspection | 25.10 seconds |
| Direct inspection | 3.54 seconds |
| Sum of individual execution times | 28.64 seconds |

The system processed 128 component-level inspection entries across four images.

Runtime depends on image resolution and available hardware.

---

## Current limitations

The implementation is a classical computer vision prototype evaluated on the supplied assignment datasets.

Its current limitations include:

- Dependence on approximate CAD-to-real spatial alignment.
- Dependence on a complete reference assembly for reference-based inspection.
- Reduced reliability for small, fragmented and occluded components.
- Possible interference from neighboring edges during geometric verification.
- Dataset-specific experimental classification thresholds.
- No independent accuracy evaluation on unseen assemblies.
- Input paths configured for the supplied test cases.

The uncertain and non-inspectable predictions are retained in the reports to make these limitations explicit.

## Further development

The next improvements would focus on automatic image registration, more robust shape descriptors, adaptive thresholds and multi-view inspection.

A learning-based verification module could also be introduced for components whose appearance cannot be reliably evaluated using classical image processing.

Independent evaluation using annotated ground-truth data would be necessary before deploying the system in a production inspection environment.

---

## Final note

This project explores how CAD segmentation information can guide real-world mechanical inspection without requiring a trained object detection model.

The main design decision is to combine multiple sources of visual evidence rather than treating a single appearance difference as proof of component absence.

The resulting implementation provides interpretable inspection measurements, visual annotations and structured component-level reports.

**Nukala Akshith Kumar**  
VizExperts AI Developer Intern Assignment
