# Edge Deployment Protocol

The revised manuscript separates desktop single-model inference speed from the complete Linux onboard pipeline.

## Pipeline

```text
image acquisition
-> resize / normalization
-> HSDNet inference
-> conventional NMS
-> TCF structural-consistency filtering
-> result caching
```

The deployed model is exported/accelerated with TensorRT, with GPU-side preprocessing used to reduce unnecessary CPU-GPU transfer.

## Original deployment measurements (Table 3)

| Metric | Result |
|---|---:|
| single-model FPS on Windows platform | 198 |
| stable FPS on Linux edge device | 28 |
| average end-to-end latency | 33.7 ms |
| P95 latency | 44.6 ms |
| peak device memory | 1853 MB |
| continuous operation duration | 60 min |
| peak temperature | 63.1 °C |
| thermal throttling | No |
| mAP@0.5 degradation after quantization | No obvious degradation |

The Windows and Linux FPS values use different hardware/processing scopes and should not be interpreted as directly comparable benchmarks.

## Continuous-operation check

The complete edge pipeline is run continuously for 60 min while monitoring throughput, device memory, temperature, runtime interruption, memory overflow, and thermal throttling.

## Real-flight failure review

The revised manuscript manually reviews 150 representative real-flight frames and reports four missed defect instances and three residual false positives. Misses mainly involve extremely small or partially occluded defects; residual false positives mainly involve tower edges, reflections, and repetitive structures.
