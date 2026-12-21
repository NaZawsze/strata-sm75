# Strata `sm75` TP2 Optimization (`K8V4` & `K8V8`)

基于 [Niko1221/Strata](https://github.com/Niko1221/Strata) **v0.2.31**，面向 **双卡 NVIDIA Turing (`sm_75`)** GPU（在 `2× Tesla T10 16GB` 实机调优验证，兼容 T4 / RTX 2080 Ti / Quadro RTX 等双卡 `sm_75`）定制优化的 `strata-split-2` 推理引擎与控制面补丁。

## Docker Hub 预构建镜像

* **K8V4 版（默认推荐：K `int8` + V `q4_0`，支持单路 500K / 多路 464K 1主+3子）**：
  * `docker pull nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v4`
  * `docker pull nazawsze/strata-sm75:latest`
* **K8V8 版（默认 `FNX_KV=int8`：K `int8` + V `int8`，更高 V 精度，384K 上下文）**：
  * `docker pull nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v8`

> 说明：两个镜像底层均包含同一套自研 `strata-split-2-sm75` 二进制（同时支持 `FNX_KV=k8v4` 与 `FNX_KV=int8`），仅默认环境变量不同；运行时也可通过 `FNX_KV` 切换。

## 实测对比（`2× Tesla T10 16GB`, `Qwen4-35B-A3B-UD-IQ4_XS`）

| 模式 / 版本 | 最大上下文 | 并发 | 短 Decode | 32K Prefill | 426K / 488K Prefill | 剩余显存 (GPU0 / GPU1) |
|---|---|---:|---:|---:|---:|---|
| 原 `0.2.27` K8V4 | 500K | 1 | 176.5 tok/s | 2,720 tok/s | 1,761 / 1,652 tok/s | ~102 / 1,042 MiB |
| 上游 `0.2.31` Stock | 500K | 1 | 127.3 tok/s | 2,344 tok/s | 2,297 / 2,182 tok/s | 3,102 / 2,230 MiB |
| **本仓库 K8V4 500K** | **500K (`524288`)** | 1 | **175.7 tok/s** (`426K 116.3`) | **3,494.3 tok/s** | **3,102.3 / 3,006.3 tok/s** | 100 / 1,040 MiB |
| **本仓库 K8V4 1+3子代理** | **464K池 (`475136`)** | **4** | 单路 160 / 3路重上下文各 45~65 tok/s | — | 共享池实得 468,480 tok | 187 / 1,127 MiB |
| **本仓库 K8V8 384K** | **384K (`393216`)** | 1 | **201.8 tok/s** | **3,518.0 tok/s** (`ZX-9173` 通过) | — | **257 / 1,197 MiB** |

## 核心源码改动

1. **`engine/src/split/src/`（`sm75` TP2 CUDA 优化）**：
   * `qsa.cuh` / `prefill.cu` / `kernels.cu`：QSA 一次性采样 Top-K 选择、双卡按行对半切分 QSA 打分+选择并复用 `yidx` 缓冲、`4×64` 合并访存重构 `k_idx_score_tc`。
   * `attn_prompt.cuh`：`k_pf_attn` 针对 `ATT_QPK=8` 改用 `m8n32k16` WMMA 消除 50% 行浪费并降低共享内存实现 `2 CTAs/SM`。
   * `gdn_prompt.cuh` / `pf_common.cuh`：`GCH_CH=16` 消除局部栈溢出达成 `2 CTAs/SM`，`k_q8s_f16` 向量化读写。
   * `moe_mma_iq.cuh`：`T_IQ4_XS` 改为 `uint2` 合并加载 + 纯寄存器 `__byte_perm` LUT（位级零误差 `2.29x`）。
   * `session.cpp`：MTP 自适应动态耗时校准（`--spec 6` + `FNX_DRAFT_DYN=1`）。
2. **`terminal/`（`0.2.31` 控制面补丁）**：
   * 放开 `sm_75` 自动/强制进入 `strata-split-2` 路径、透传 `FNX_KV` / `FNX_KV_TIGHT` / `FNX_DRAFT_DYN` 等参数、放开免密只读监控 `/metrics` 与 `/v1/telemetry`。

## 从源码编译 `strata-split-2-sm75`

```bash
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_SPLIT_ARCH=75 \
  -DSTRATA_SPLIT_CARDS=2 \
  -DSTRATA_SPLIT_PF_JOB=64
ninja -j 12 -C build strata-split-2
```

详细优化过程、剖析数据与回滚记录见 [docs/T10_Strata_Qwen4_优化与进度报告.md](./docs/T10_Strata_Qwen4_优化与进度报告.md)。

## 快速启动（二选一：免拉新镜像 `-v` 挂载 / 直接拉 Docker Hub 镜像）

### 方式 1：已有官方 `0.2.31-cuda13` 镜像时（只需下载 62 MB 二进制 + 宿主机 `-v` 挂载，免重下 6.7 GB）

```bash
# 1) 下载 62 MB 自研优化二进制（一次即可）
curl -L -o bin/strata-split-2-sm75 \
  https://github.com/NaZawsze/strata-sm75/releases/download/v0.2.31-sm75/strata-split-2-sm75
chmod +x bin/strata-split-2-sm75

# 2) k8v4 分支：512K 单路 或 464K+3Agent 并发二选一
docker compose -f docker-compose.hostmount-512k.yaml up -d
# 或：
docker compose -f docker-compose.hostmount-464k-3agents.yaml up -d

# 3) k8v8 分支（384K）：
docker compose -f docker-compose.hostmount.yaml up -d
```

### 方式 2：全新机器直接拉取 Docker Hub 成品镜像（已内置二进制与 5 个补丁）

* **`k8v4` 分支**：`docker compose up -d`（512K）或 `docker compose -f docker-compose.464k-3agents.yaml up -d`（464K + 3 Agent）
* **`k8v8` 分支**：`docker compose up -d`（384K，`FNX_KV=int8`）
* 默认 API Key：`sk-strata-t10-secret`（端口 `8002`）
