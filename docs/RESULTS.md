# Results Snapshot

These results were frozen in the source research workspace before extracting this lightweight paper-code repository.

## Core Retain-k Sweep

Full-core datasets: `cropped` and `dataset_v0`.

Base configuration: historical paper configuration with `global_single_top_logit` foreground update and `heuristic_filter_cluster_middle` final selection.

| retain_k | Mean IoU | Cropped IoU | Dataset_v0 IoU | Mean Dice | Mean HD95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.853305 | 0.818401 | 0.888209 | 0.914821 | 21.110360 |
| 2 | **0.868929** | **0.829644** | **0.908214** | **0.925680** | **19.681332** |
| 3 | 0.832711 | 0.785388 | 0.880034 | 0.900699 | 24.742430 |
| 5 | 0.827938 | 0.776171 | 0.879704 | 0.896749 | 25.141455 |
| 8 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |
| 10 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |
| 15 | 0.827718 | 0.776171 | 0.879266 | 0.896624 | 25.165201 |

Decision: use `retain_k=2`.

## WBS/Raabin s110 Protocol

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

This setting improves over the earlier Round14 frozen result on `round13_gtbbox_s110` (IoU around `0.821`) and the remembered manuscript WBS value around `0.8311`.
