
==========
== CUDA ==
==========

CUDA Version 12.8.1

Container image Copyright (c) 2016-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This container image and its contents are governed by the NVIDIA Deep Learning Container License.
By pulling and using the container, you accept the terms and conditions of this license:
https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license

A copy of this license is made available in this container at /NGC-DL-CONTAINER-LICENSE for your convenience.

### TV vs BF16（test12/sampled，teacher-forced，95% cluster-bootstrap CI）

| 配置 | CP passes | Talker TV ↓ | CP TV（全部 15）↓ | CP TV（已生成）↓ | CP TV（tail）↓ | argmax 一致（已生成）↑ |
|---|---:|---|---|---|---|---:|
| kopt | 15 | 0.014 [0.013, 0.015] | 0.157 [0.153, 0.160] | 0.157 [0.153, 0.160] | — | 76.4% |
| kopt+T4tc_qg+K12h | 12 | 0.063 [0.057, 0.069]（▲339%） | 0.257 [0.248, 0.267]（▲64%） | 0.202 [0.195, 0.210] | 0.476 [0.458, 0.493] | 69.9% |
| kopt+T4tc_qg+K10h | 10 | 0.063 [0.057, 0.069]（▲339%） | 0.312 [0.301, 0.322]（▲99%） | 0.194 [0.187, 0.203] | 0.546 [0.529, 0.563] | 71.0% |

每個 codebook 的 CP TV ↓（1 → 15）：

| 配置 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kopt | 0.07 | 0.10 | 0.11 | 0.13 | 0.14 | 0.14 | 0.15 | 0.16 | 0.17 | 0.18 | 0.18 | 0.19 | 0.20 | 0.21 | 0.21 |
| kopt+T4tc_qg+K12h | 0.13 | 0.16 | 0.17 | 0.19 | 0.20 | 0.20 | 0.21 | 0.22 | 0.23 | 0.23 | 0.24 | 0.24 | 0.40 | 0.49 | 0.54 |
| kopt+T4tc_qg+K10h | 0.13 | 0.16 | 0.17 | 0.19 | 0.20 | 0.20 | 0.21 | 0.22 | 0.23 | 0.23 | 0.40 | 0.50 | 0.57 | 0.61 | 0.65 |

### TV vs BF16（test12/greedy，teacher-forced，95% cluster-bootstrap CI）

| 配置 | CP passes | Talker TV ↓ | CP TV（全部 15）↓ | CP TV（已生成）↓ | CP TV（tail）↓ | argmax 一致（已生成）↑ |
|---|---:|---|---|---|---|---:|
| kopt | 15 | 0.013 [0.011, 0.015] | 0.159 [0.157, 0.162] | 0.159 [0.157, 0.162] | — | 75.1% |
| kopt+T4tc_qg+K12h | 12 | 0.060 [0.056, 0.065]（▲359%） | 0.270 [0.260, 0.281]（▲70%） | 0.208 [0.201, 0.217] | 0.516 [0.493, 0.541] | 68.4% |
| kopt+T4tc_qg+K10h | 10 | 0.060 [0.056, 0.065]（▲359%） | 0.327 [0.315, 0.340]（▲106%） | 0.198 [0.191, 0.207] | 0.585 [0.561, 0.610] | 69.8% |

每個 codebook 的 CP TV ↓（1 → 15）：

| 配置 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kopt | 0.07 | 0.10 | 0.11 | 0.12 | 0.14 | 0.14 | 0.15 | 0.16 | 0.17 | 0.18 | 0.19 | 0.20 | 0.21 | 0.22 | 0.23 |
| kopt+T4tc_qg+K12h | 0.12 | 0.16 | 0.18 | 0.19 | 0.20 | 0.21 | 0.22 | 0.23 | 0.23 | 0.24 | 0.25 | 0.26 | 0.44 | 0.53 | 0.58 |
| kopt+T4tc_qg+K10h | 0.12 | 0.16 | 0.18 | 0.19 | 0.20 | 0.21 | 0.22 | 0.23 | 0.23 | 0.24 | 0.44 | 0.54 | 0.61 | 0.65 | 0.68 |

