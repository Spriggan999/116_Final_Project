> Historical results from the pre-adaptation baseline. Current snapshots reuse these weights with updated fuel controls; rerun benchmark.py into a fresh output directory for current accuracy/fuel.

| Model | Completed | Mean unaligned error (m) | Mean unaligned RMSE (m) | Mean Sim(3) ATE (m) | Max fuel/frame | Mean fuel/frame |
|---|---:|---:|---:|---:|---:|---:|
| 2_deterministic | 10/10 | 1.18886 | 1.37939 | 0.46748 | 99,263 | 42,840.9 |
| patch_quality | 10/10 | 1.24296 | 1.45057 | 0.50862 | 146,536 | 48,977.2 |
| patch_tracker | 10/10 | 3.43514 | 4.01946 | 1.78811 | 168,678 | 57,736.5 |
| measurement_confidence | 10/10 | 0.95939 | 1.11220 | 0.45135 | 99,728 | 42,886.8 |
| compute_controller | 10/10 | 1.27349 | 1.46808 | 0.49607 | 99,435 | 41,789.5 |
| translation_scale | 10/10 | 1.72164 | 2.00255 | 0.40641 | 99,572 | 42,860.0 |
