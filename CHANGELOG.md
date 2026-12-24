# Changelog

## Unreleased — HSDNet reference implementation

- Follow Sections 3.1–3.4 for S2D order, projected residual, single head gate, DFL projection before scaling and loss reductions. Earlier HSDNet checkpoints require the original code.
- Build the model locally, enable the online augmentation gate in training and apply optional TCF after NMS in standalone validation.
- Align the repository with the original measurements in Tables 5, 8 and 9, including the Hammer and Nest columns, the default alpha row and overall recall. Add the fixed-confidence control.
- Distinguish the article DOI, its cited software archive and this later working version. Keep local implementation checks separate from the original experimental results.

## v1.1.0 — 2026-08-25

This release aligns the public repository with the revised manuscript.

### Model/code alignment
- Updated manuscript title and repository description.
- Corrected `SE_SPDConv` so the S2D + convolution path is followed by SE channel recalibration.
- Updated `SplitOmniFusion` to use `OmniKernelLite` and the manuscript default `alpha=0.50`.
- Updated `Detect_SEPS` to match the revised description: scale-specific 1x1 alignment, shared 3x3 enhancement, SE recalibration, decoupled classification/regression, DFL, and scale-wise regression multipliers.
- Clarified that TCF is deterministic post-processing rather than a learnable network component.
- Updated the default TCF threshold to `tau=0.30` and aligned the six-class host/defect configuration with the revised manuscript.

### Reproducibility
- Expanded training settings to include cosine LR, warm-up, seed/determinism, close-Mosaic, loss gains, validation NMS IoU, and max detections.
- Added a bbox-aware reference implementation of the custom augmentation gate.
- Added/updated model registration instructions for Ultralytics YOLO11.

### Experimental summaries
- Added LiteYOLO-ID and IDD-YOLO to the main comparison summary.
- Added category-wise multi-model AP results.
- Added full progressive and independent ablation metrics.
- Added repeated SE-SPDConv runs and SplitOmniFusion alpha sensitivity.
- Corrected TCF terminology from `Defect FPS` to `Defect FPs` and aligned Broken AP at tau=0.3 to 83.4%.
- Replaced the obsolete InsPLAD-only generalization summary with MPID, PLAD, and DatasetNinja/Insulator-Defect Detection results.
- Added sustained edge-deployment statistics (memory, continuous operation, latency, temperature) and real-flight failure-case summary.

## v1.0.x
Initial public repository and archive release.
