# Deployment Results

## System-level metrics

| Metric | Result |
|---|---:|
| single-model FPS on Windows platform | 198 |
| stable FPS on Linux edge device | 28 |
| average end-to-end latency / ms | 33.7 |
| P95 latency / ms | 44.6 |
| peak device memory / MB | 1853 |
| continuous operation duration / min | 60 |
| peak temperature / °C | 63.1 |
| thermal throttling | No |
| mAP@0.5 degradation after quantization | No obvious degradation |

Desktop FPS is a single-model benchmark. Edge FPS is the complete onboard pipeline and is not directly comparable to desktop FPS.

## Sustained operation

The complete edge-side pipeline was operated continuously for 60 min. Throughput remained close to 28 FPS and no memory overflow, runtime interruption, or thermal throttling was observed.

## Representative real-flight review

| Item | Count |
|---|---:|
| selected real-flight frames | 150 |
| missed defect instances | 4 |
| residual false-positive detections | 3 |

Missed detections mainly involved extremely small or partially occluded defects. Residual false positives were mainly associated with tower edges, local reflections, and repetitive structural textures.
