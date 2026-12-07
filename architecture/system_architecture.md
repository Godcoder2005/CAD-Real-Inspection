
# System Architecture

```mermaid
flowchart TD
    A[Input Dataset] --> B[CAD Image]
    A --> C[Real Image]
    A --> D[Segmentation Mask]
    A --> E[JSON Component Mapping]

    B --> F[Image Preprocessing]
    C --> F
    D --> G[Component Mask Extraction]
    E --> G

    F --> H[Component Localization]
    G --> H

    H --> I{Inspection Mode}

    I -->|Reference Available| J[Reference-Based Inspection]
    I -->|No Reference| K[Direct CAD-to-Real Inspection]

    J --> L[Pixel Change Detection]
    J --> M[Gradient and Edge Retention]
    J --> N[Structural Similarity]

    K --> O[Connected Component Analysis]
    K --> P[Appearance Feature Extraction]
    K --> Q[Geometric Boundary Matching]

    L --> R[Rule-Based Classification]
    M --> R
    N --> R
    O --> R
    P --> R
    Q --> R

    R --> S[Present]
    R --> T[Absent]
    R --> U[Present Modified]
    R --> V[Likely Absent]
    R --> W[Uncertain]
    R --> X[Not Inspectable]

    S --> Y[Output Generation]
    T --> Y
    U --> Y
    V --> Y
    W --> Y
    X --> Y

    Y --> Z1[Annotated CAD Image]
    Y --> Z2[Annotated Real Image]
    Y --> Z3[JSON Inspection Report]
```
