> Historical results from the pre-adaptation baseline. Current snapshots reuse these weights with updated fuel controls; rerun benchmark.py into a fresh output directory for current accuracy/fuel.

| Model | Completed | Mean unaligned error (m) | Mean unaligned RMSE (m) | Mean Sim(3) ATE (m) | Max fuel/frame | Mean fuel/frame |
|---|---:|---:|---:|---:|---:|---:|
| solution_lite | 10/10 | 1.88980 | 2.17024 | 0.68198 | 44,800 | 24,799.1 |
| lite_patch_quality | 10/10 | 1.86844 | 2.13876 | 0.68315 | 45,822 | 25,231.9 |
| lite_patch_tracker | 10/10 | 3.65141 | 4.23368 | 1.91111 | 59,690 | 24,725.7 |
| lite_measurement_confidence | 10/10 | 1.71438 | 1.97131 | 0.62005 | 44,800 | 24,827.7 |
| lite_compute_controller | 10/10 | 1.96786 | 2.24743 | 0.69617 | 44,830 | 24,532.2 |
| lite_translation_scale | 10/10 | 1.92454 | 2.21852 | 0.64646 | 44,800 | 24,800.8 |
