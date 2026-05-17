# Results Snapshot

This page reports reference results for the released implementation and configuration.

## Retained-Mask Selection Sweep

Datasets: `cropped` and `dataset_v0`.

Base configuration: `configs/pipeline.json`, with the final selector configured as heuristic filtering followed by area-based clustering.

| retain_k | Mean IoU | Cropped IoU | Dataset_v0 IoU | Mean Dice | Mean HD95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.853305 | 0.818401 | 0.888209 | 0.914821 | 21.110360 |
| 2 | **0.868929** | **0.829644** | **0.908214** | **0.925680** | **19.681332** |
| 3 | 0.832711 | 0.785388 | 0.880034 | 0.900699 | 24.742430 |
| 5 | 0.827938 | 0.776171 | 0.879704 | 0.896749 | 25.141455 |
| 8 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |
| 10 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |
| 15 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |

Selected setting: `retain_k=2`.

## Extended Evaluation Protocol

Dataset: `round13_gtbbox_s110`, n = 1145.

Selected setting: `retain_k=2`.

| Metric | Value |
| --- | ---: |
| IoU mean | 0.855458 |
| IoU median | 0.886248 |
| Dice mean | 0.919413 |
| HD95 mean | 18.804454 |
| IoU < 0.75 count | 122 |
| IoU < 0.50 count | 8 |
