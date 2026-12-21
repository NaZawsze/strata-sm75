# Strata `sm75`（双卡 Turing TP2 优化版：K8V4 & K8V8）

> 基于 [Niko1221/Strata](https://github.com/Niko1221/Strata) **`v0.2.31`** · Docker Hub：[`nazawsze/strata-sm75`](https://hub.docker.com/r/nazawsze/strata-sm75) · 二进制发布：[`v0.2.31-sm75`](https://github.com/NaZawsze/strata-sm75/releases/tag/v0.2.31-sm75)

本仓库是面向 **双卡 NVIDIA Turing（`sm_75` 架构）GPU**（已在 `2× Tesla T10 16GB` 实机调优验证，兼容 T4 / RTX 2080 Ti / Quadro RTX 等双卡环境）打造的 **Qwen4-35B-A3B (`UD-IQ4_XS`)** 高性能推理版本：保留了 Strata `0.2.31` Web 前端与控制面特性，同时融合并深度优化了双卡 `sm_75` `strata-split-2` 推理引擎。

* **成品镜像仓库（Docker Hub）**：https://hub.docker.com/r/nazawsze/strata-sm75
  * `nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v4`（及 `:latest`，512K 单路 / 464K+3Agent）
  * `nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v8`（384K K int8 + V int8）
* **已有官方镜像快速升级**：使用各分支的 `docker-compose.hostmount*.yaml`（官方 `ghcr.io/niko1221/strata:0.2.31-cuda13` + `-v` 挂载 [Release](https://github.com/NaZawsze/strata-sm75/releases/tag/v0.2.31-sm75) 的 `62 MB` 二进制与本仓库 5 个 `.py` 补丁）。

---

## 适用范围与兼容性边界（务必先看）

| 维度 | 当前实际验证（100% 实测通过） | 代码理论支持（兼容未逐一压测） | 明确不支持（切勿混用） |
|---|---|---|---|
| **GPU 硬件** | **双卡 `Tesla T10 16GB`**（`sm_75`，32 GB 总显存，主机 32 GB RAM + 16 GB SSD Swap，PCIe x8 host-ring） | 其它**恰好 2 张** NVIDIA Turing **`sm_75`** GPU 且总显存 ≥ 32 GB（如 `2× Tesla T4 16GB`、`2× Quadro RTX 5000/6000/8000`、`2× RTX 2080 Ti 22GB 魔改版`） | 单卡、3/4/8 卡；非 `sm_75` 架构（Ampere `sm_86`、Ada `sm_89`、Blackwell `sm_120` 等，二进制编译参数硬绑定 `STRATA_SPLIT_ARCH=75, CARDS=2`）；双卡总显存 < 24 GB（如标准 `2× 2080 Ti 11GB` 放不下全量专家+长上下文） |
| **模型架构** | **`Qwen4-35B-A3B`**（`NL=40 + MTP`, `256` 专家 `top-8`, `N=2048, FF=512`） | 同几何微调衍生版（如 Qwen4-35B-A3B Abliterated 等完全同结构 GGUF） | `Qwen3.8-Flash-Next`（48层/512专家）、`Qwen3.8-27B` Dense 等其它几何模型（`model.hpp` 与 `split_engine.py` 已硬编码 `40层/256专家`） |
| **量化格式** | **`UD-IQ4_XS`**（全量 256 专家常驻显存，含视觉 `mmproj-Q8_0.gguf` + `trunk40-UD-IQ4_XS.gguf` 与 `mtp-rt`；`Step 5b` 寄存器 PRMT 解量化重点针对 `T_IQ4_XS` 调优） | `IQ2_S`、`IQ3_XXS`、`IQ3_S`、`Q2_0`、`IQ4_NL`、`Q4_0`、`Q4_K`、`Q5_K`、`Q5_1`、`Q8_0`（源码 `EXPERT_TYPES` 与内核均支持；在 32 GB 总显存双卡上，高于 `IQ4_XS` 的码率通常放不下全量专家） | `.strata` 私有专有格式（仅支持 GGUF）、未在 `EXPERT_TYPES` 中的其它量化格式 |

> 一句话总结：**当前成品二进制与镜像专门面向“双卡 Turing `sm_75`（≥32 GB 总显存）+ `Qwen4-35B-A3B`”**；并非只硬编码支持 `UD-IQ4_XS` 一款量化（代码兼容 `IQ2_S~Q8_0` 等多种 GGUF 专家量化），但在 32 GB 双卡 T10 上只有 `UD-IQ4_XS` 级别体积能在全量专家常驻显存的同时留出 384K～500K 上下文空间，且当前端到端速度与正确性仅针对 **`2× T10 + Qwen4-35B-A3B-UD-IQ4_XS`** 做过完整实测。

---

## 一、 我们做了什么 & 做了哪些核心优化

### 1. CUDA 内核与推理引擎无损优化（Step 1 – Step 5，`engine/src/split/src/`）
在保持 `decode` 不低于 `0.2.27`、位级/检索（`ZX-9173`）与视觉识图 100% 正确的前提下，先修复回退了源码残留的未部署 `MTP 256K` 窗口实验以恢复全上下文 MTP，并加入 `FNX_PF_PROF=1` 阶段级剖析，随后逐项实施：

1. **Step 1 — QSA 一次性采样 Top-K 选择（`qsa.cuh`）**：将 `k_idx_select` 4 轮 radix 全量扫描改为采样 Top-K 选择，`376K` 下 `qsa_pick` 从 `33,630 ms` 降至 `10,473 ms`（**-68.9%**）。
2. **Step 2 / 2b — 双卡分工 QSA 计算 + `yidx` 复用（`qsa.cuh`, `kernels.cu`, `prefill.cu`）**：消除原版两张卡在每个 Attention 层重复算同一份 QSA scores+selection 的 2 倍冗余，改为 GPU0/GPU1 按行对半切分计算后互换结果并复用 `yidx` 缓冲；`qsa_score` 再降 **-49.9%** 且零新增显存。
3. **Step 3a — `4×64` 合并访存重构 `k_idx_score_tc`（`qsa.cuh`）**：优化 QSA 打分内核访存合并，使 `qsa_score` 较基线累计降幅达 **-72.1%**。
4. **Step 3b — `k_pf_attn` 精确 `m8n32k16` WMMA（`attn_prompt.cuh`, `kernels.cu`）**：针对 `ATT_QPK=8` 消除原 16-row tile 的 50% 行浪费，共享内存 `AP_SMEM` 由 `42.44 KiB` 降至 `30,176 B` 达成 **2 CTAs/SM**；`att_compute` 耗时下降 **-53.4%**（同步修复 `k8v4` 下隐式精度转换问题）。
5. **Step 4 — GDN 消除局部栈溢出 + 向量化读写（`gdn_prompt.cuh`, `pf_common.cuh`）**：将 `sm_75` 的 `GCH_CH` 设为 `16` 消除 `344 B` 局部栈溢出并压低 SMEM 实现 **2 CTAs/SM**（`gdn_core` `-33.2%`）；`k_q8s_f16` 改为 `uint2/uint4` 向量化读写（微基准 `1.64x`，位级 `bit_diff=0`）。
6. **Step 5a — MTP 自适应动态校准（`session.cpp`）**：针对 T10 实测步长重写 EMA 实时校准 `round_ms_est` 与 `draft_call_ms_est`（放宽 `--spec 6` + `FNX_DRAFT_DYN=1` + `FNX_DRAFT_PROBE=16`），`426K` 长上下文 decode 从 `112.4` 升至 **`116.3 tok/s`**（短 decode `175.7 tok/s`）。
7. **Step 5b — `T_IQ4_XS` 合并加载与寄存器 PRMT 解量化（`moe_mma_iq.cuh`）**：MoE `ffn_gate/up_exps` 改用 `uint2` 合并加载 + 纯寄存器 `__byte_perm` LUT 查表（微基准 **2.29x**，位级 `max_diff=0`），`488K` prefill 突破 **`3,006.3 tok/s`**（对比原 `0.2.27` 提速 **+82.0%**）。

*(此外实测排除了 `FNX_PF_MOE_Q8=1`、定制融合 WMMA GEMM、`m16n8k8`、`HCSPLIT` 等多项负收益或 `sm_80+` 专属方案，确保上线路径零回退。)*

### 2. 控制面补丁、多 Agent 并发调优与 `K8V8` 支持
* **`0.2.31` 控制面补丁（`terminal/` 5 个 `.py`）**：放开 `sm_75` 自动/强制使用 `strata-split-2`、透传 `FNX_KV` / `FNX_KV_TIGHT` / `FNX_DRAFT_DYN` 等环境变量、放开只读监控页 `/metrics` 与 `/v1/telemetry` 免密直接查看。
* **多子代理并发与显存防撞优化（`k8v4` `464k3agents`）**：
  * 从 `--batch 8` 收敛至 **`--batch 4`（1 主代理 + 3 子代理）**，回收 4 条闲置 lane 与多余 CUDA Graph 显存后，将共享 KV 池反哺扩充至 **`475,136`（`464K` 池，实得 `468,480` 位置，`+46,080` tokens）**，加载仍保留 `187 / 1,127 MiB` 安全显存；
  * 配合客户端设置 `428K`（`438,272`）触发压缩，人为留出约 `4 万` tokens 防撞余量；
  * 调整 `conversation-cache-mib` 为 `8192`（避免 32 GB 主机把活跃页挤进 Swap），并修正 `STRATA_ADMIT_SHORT_FIRST=32768`（按 token 数优先准入短 prompt 子代理）。
* **新增 `K8V8`（`384K`，`FNX_KV=int8`）高精度版本**：同一二进制动态切换为 K `int8` + V `int8`，实测短解码 **`201.8 tok/s`**、`32K` prefill **`3,518.0 tok/s`**（`ZX-9173` 通过）、剩余显存 **`257 / 1,197 MiB`**。

---

## 二、 分支与版本选择

| 分支 | KV 格式 | 推荐场景 | 上下文 / 并发 | 对应 Compose 文件 |
|---|---|---|---|---|
| **`k8v4`** | `K int8 + V q4_0` | **主力推荐**：长上下文、多 Agent 并发 | **512K** (`524288`, 单路) / **464K 池** (`475136`, `--batch 4` 1主+3子) | `docker-compose.yaml` / `docker-compose.464k-3agents.yaml` / `docker-compose.hostmount-*.yaml` |
| **`k8v8`** | `K int8 + V int8` | **更高 V 精度**（`FNX_KV=int8`） | **384K** (`393216`, 单路) | `docker-compose.yaml` / `docker-compose.hostmount.yaml` |
| **`main`** | 总览源码库 | 查看全部优化源码、Dockerfile 与文档 | — | 详见 `deploy/sm75-tp2/` |

---

## 三、 准备模型文件（所有方式通用）

部署目录下需要准备官方或转换好的 `Qwen4-35B-A3B-UD-IQ4_XS` 模型与配套组件，放入 `./models/UD-IQ4_XS/`：
* `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` & `-00002-of-00002.gguf`
* `mtp-rt/`（包含 `draft_vocab.bin` 等 MTP 草稿层文件）
* `mmproj-Q8_0.gguf`、`trunk40-UD-IQ4_XS.gguf`（开启 `--vision` 视觉识图时需要）
* `./data/Strata-data/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer`（Strata 词表/pack 数据）

> **宿主机内存与初始化提示**：
> * 开启 `--conversation-cache-mib 8192` / `10240` 时，若物理内存为 32 GB，建议主机配 **16 GB SSD Swap**（`vm.swappiness=10`）防止长会话缓存触发 OOM；64 GB 内存可直接全内存运行。
> * 全新空 `./data` 目录首次启动需已包含 `/data/Strata-data/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer`（可通过官方镜像首次拉起自动生成一次 packs，或从已有 Strata data 目录复制）；另外 Compose 中直接通过 `--config ...json`（`:ro`）启动时，实际生效的 `api_key`、`--max-context`、`--batch` 与 `env` 以对应 `.json` 配置文件为准。

---

## 四、 使用方法（三选一）

### 方式 1：直接拉取 Docker Hub 成品镜像运行（最省事，适合新部署）

成品镜像已经内置编译好的 `strata-split-2-sm75` 和全部 5 个控制面补丁，无需手动下载补丁或编译：

#### A. 运行 `k8v4`（推荐）
```bash
git clone -b k8v4 https://github.com/NaZawsze/strata-sm75.git
cd strata-sm75

# 1) 512K 单路长上下文版（默认，模型名: qwen4-35b-a3b-ud-iq4_xs_500k）
docker compose up -d

# 2) 或运行 464K 共享池 + 1主+3子代理多并发版（模型名: qwen4-35b-a3b-ud-iq4_xs_464k3agents）
docker compose -f docker-compose.464k-3agents.yaml up -d
```

#### B. 运行 `k8v8`（K int8 + V int8 高精度版）
```bash
git clone -b k8v8 https://github.com/NaZawsze/strata-sm75.git
cd strata-sm75

# 384K 上下文（模型名: qwen4-35b-a3b-ud-iq4_xs_k8v8_384k）
docker compose up -d
```

---

### 方式 2：已有官方 `0.2.31-cuda13` 镜像，使用宿主机 `-v` 挂载补丁（免重下 6.7 GB 镜像）

如果你机器上原本就有官方上游镜像 `ghcr.io/niko1221/strata:0.2.31-cuda13`，只需要下载 **1 个 `62 MB` 优化引擎二进制**，其余 **5 个 Python 补丁文件**直接从本仓库通过 `-v` 挂载覆盖容器文件即可运行：

```bash
# 以 k8v4 分支为例（k8v8 分支同理）：
git clone -b k8v4 https://github.com/NaZawsze/strata-sm75.git
cd strata-sm75

# 1) 从 GitHub Release 下载 62 MB 预编译 sm75 引擎二进制
mkdir -p bin
curl -L -o bin/strata-split-2-sm75 \
  https://github.com/NaZawsze/strata-sm75/releases/download/v0.2.31-sm75/strata-split-2-sm75
chmod +x bin/strata-split-2-sm75

# 2) 直接启动宿主机挂载版 Compose（复用官方 0.2.31 镜像 + -v 挂载仓库补丁）
# k8v4 512K 单路：
docker compose -f docker-compose.hostmount-512k.yaml up -d
# 或 k8v4 464K + 3 Agents 多并发：
docker compose -f docker-compose.hostmount-464k-3agents.yaml up -d

# （若在 k8v8 分支，同样下载上述 bin/strata-split-2-sm75 后执行：）
# docker compose -f docker-compose.hostmount.yaml up -d
```

---

### 方式 3：补丁怎么手动集成到已有环境 / 从源码编译

1. **5 个 Python 控制面补丁**（与容器内路径一一对应）：
   * `terminal/strata_control/split_engine.py` → `/opt/strata/terminal/strata_control/split_engine.py`
   * `terminal/strata_control/qwen4_family.py` → `/opt/strata/terminal/strata_control/qwen4_family.py`
   * `terminal/strata_control/vision_reader.py` → `/opt/strata/terminal/strata_control/vision_reader.py`
   * `terminal/strata_cli/launch/runner.py` → `/opt/strata/terminal/strata_cli/launch/runner.py`
   * `terminal/serve/server.py` → `/opt/strata/terminal/serve/server.py`
2. **1 个 `sm75` 引擎二进制**：
   * 放到容器 `/opt/strata/components/shapes/q4_lite/engine/0.1.79-linux-x86_64-cuda-cuda13/strata-split-2-sm75`（`chmod +x`）
3. **关键运行环境变量**：
   * `STRATA_SPLIT_ENGINE=on`（强制启用双卡 split 引擎）
   * `FNX_KV=k8v4`（K8V4 模式）或 `FNX_KV=int8`（K8V8 模式）
   * `FNX_KV_TIGHT=1`、`FNX_PF_ROWS=3072`、`FNX_PF_PASS=2`、`FNX_ONEHOP=2`、`FNX_PEER=0`、`FNX_ARENA=0`、`FNX_EXPERT_RAM_GIB=off`
   * `STRATA_MTP_K=6`、`FNX_DRAFT_DYN=1`、`FNX_DRAFT_ADAPT=1`、`FNX_DRAFT_PROBE=16`、`STRATA_MTP_LOOKUP=15`
   * 多并发推荐补充：`PARALLEL=4`、`STRATA_ADMIT_SHORT_FIRST=32768`、`STRATA_ADMIT_MAX_WAIT_S=25`
4. **从源码自行编译引擎**（CUDA 13 环境）：
   ```bash
   cmake -S engine -B build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_BUILD_SPLIT=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
     -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=flash_next \
     -DSTRATA_SPLIT_ARCH=75 -DSTRATA_SPLIT_CARDS=2 -DSTRATA_SPLIT_PF_JOB=64
   ninja -j 12 -C build strata-split-2
   ```

---

## 五、 启动验证与客户端连接

1. **查看服务状态**（首次冷加载权重约 45～55 秒）：
   ```bash
   curl http://127.0.0.1:8002/health
   curl -H "Authorization: Bearer sk-strata-t10-secret" http://127.0.0.1:8002/v1/models
   # 只读监控面板 & metrics（已放开免密访问）：
   # 浏览器打开 http://<服务器IP>:8002/#monitor
   ```
2. **客户端接入配置**（OpenCode / ZCode / 任意 OpenAI & Anthropic 兼容客户端）：
   * **Base URL**：`http://<服务器IP>:8002/v1`
   * **API Key**：`sk-strata-t10-secret`（仅供内网使用，如需公网暴露请修改 Compose 与 JSON 中的 `api_key`）
   * **Model ID**：
     * `k8v4` 512K 版：`qwen4-35b-a3b-ud-iq4_xs_500k`
     * `k8v4` 464K+3Agent 版：`qwen4-35b-a3b-ud-iq4_xs_464k3agents`（客户端建议写 `context: 438272`，给服务端 `475136` KV 池留约 4 万 tokens 给 3 个并发子代理防换页；并限制单批并发子代理不超过 3 个）
     * `k8v8` 384K 版：`qwen4-35b-a3b-ud-iq4_xs_k8v8_384k`

---

## 六、 实测性能总览与基准机配置

> **测试机硬件与系统环境（所有对比数据均基于同一台实机测得）**
> * **主板 / 平台**：ASUS X99-WS/IPMI（已开启 `Above 4G Decoding`）
> * **CPU**：Intel Xeon E5-2643 v4 @ 3.40GHz（6 核 12 线程）
> * **内存 & 交换**：32 GB（2×16GB DDR4-2400 双通道，系统可见 `30,974 MiB`）+ `16 GiB` XFS SSD Swap（`vm.swappiness=10`）
> * **GPU**：`2× NVIDIA Tesla T10 16GB`（Turing `sm_75`，总显存 `32 GB`，功耗墙 `150 W`/卡）
> * **PCIe 链路**：实测 **`PCIe Gen3 x8`**（槽位上限 x16，`host-ring` 带宽约 `~6.2 GB/s`，未启用 P2P / NCCL；若跑满 Gen3 x16 与四通道内存成绩会更好）
> * **软件与驱动**：Linux Docker + NVIDIA Driver `610.57.04` / CUDA 13（`0.2.31-cuda13`）
> * **测试模型**：`Qwen4-35B-A3B-UD-IQ4_XS`（256 专家全常驻显存）+ `mtp-rt` + `mmproj-Q8_0.gguf`（GPU Q8 视觉）

| 版本 / 模式 | 上下文上限 | 并发 | 短 Decode | 32K Prefill | 426K / 488K Prefill | 剩余显存 (GPU0 / GPU1) |
|---|---|---:|---:|---:|---:|---|
| 原 `0.2.27` K8V4（初版 TP2 基线） | 500K | 1 | 176.5 tok/s | 2,720 tok/s | 1,761 / 1,652 tok/s | ~102 / 1,042 MiB |
| **上游 `0.2.31` 官方原生（未改动）** | 500K | 1 | 127.3 tok/s | 2,344 tok/s | 2,297 / 2,182 tok/s | 3,102 / 2,230 MiB |
| **`k8v4` 512K（本仓库）** | **512K (`524288`, ID `_500k`)** | 1 | **175.7 tok/s** (`426K 116.3`) | **3,494.3 tok/s** | **3,102.3 / 3,006.3 tok/s** | 100 / 1,040 MiB |
| **`k8v4` 464K + 3 Agents（本仓库）** | **464K池 (`475136`, ID `_464k3agents`)** | **4** | 单路 160 / 3路重上下文各 45~65 tok/s | — | 实得 468,480 KV 位置 | 187 / 1,127 MiB |
| **`k8v8` 384K（本仓库）** | **384K (`393216`, ID `_k8v8_384k`)** | 1 | **201.8 tok/s** | **3,518.0 tok/s** (`ZX-9173` 通过) | — | **257 / 1,197 MiB** |

完整阶段剖析与调优记录见 [deploy/sm75-tp2/docs/T10_Strata_Qwen4_优化与进度报告.md](deploy/sm75-tp2/docs/T10_Strata_Qwen4_优化与进度报告.md)。

---

## 七、 视觉模型（`mmproj-Q8_0.gguf`）与实战补充细节

1. **视觉模型专门改用了 `Q8_0` 量化（`mmproj-Q8_0.gguf`）**
   * 上游默认使用的是 `mmproj-BF16.gguf`（`902.8 MB`）；我们在 `terminal/strata_control/qwen4_family.py` 与运行配置中改为了 **`mmproj-Q8_0.gguf`**（`606,397,568` bytes，`sha256: dbb08cede257decfac91c11d565ad3b233fb66551b357b2af25ee22812933019`），并通过 `vision_reader.py` 默认开启 CUDA GPU 加速。
   * 实测效果：视觉塔 + 热身仅占 **`672 MiB` 显存**（省下约 ~300 MiB 宝贵显存），识图响应约 **`1.48 s`**（`blue_ok=true`, `circle_ok=true`）。
   * **部署注意**：如果你手头只有上游的 `mmproj-BF16.gguf`，在 `500K K8V4` 模式下（GPU0 仅剩 ~100 MiB）切勿直接换回 BF16，否则极易显存不足；建议量化/替换为 `mmproj-Q8_0.gguf`，或在纯文本场景从配置里去掉 `"vision"` 与 `--vision`（还能额外腾出 `672 MiB` 显存给更高上下文/多槽位）。

2. **全量专家常驻显存 + 锁主存 Embedding**
   * 本方案设置 `FNX_EXPERT_RAM_GIB=off` 与 `FNX_ARENA=0`，让 256 个路由专家全部常驻双卡显存，仅将 `token_embd` 与 `per_layer_token_embd`（约 `12.1 GB`）锁定在主机 RAM，因此单/多路生成都能维持纯 GPU 满速，不会退化到 CPU 专家卸载慢速路径。

3. **禁用 NCCL / P2P，固定走 `FNX_HOSTRING`**
   * 在双卡 T10 上实测 NCCL 2.32.7 全路线均慢于 `host-ring`（约慢 2.7%～3.3%）且 `262K+vision` 下会 OOM，因此固定 `FNX_PEER=0` + `FNX_ONEHOP=2` 走锁页主机内存交换。

4. **BIOS / 硬件与安全建议**
   * 多卡建议在主板 BIOS 打开 **`Above 4G Decoding`**，尽量保证插槽链路工作在 `PCIe Gen3 x16` 与多通道内存以提升主机交换带宽。
   * 本仓库默认配置保留了免密只读监控（`/#monitor` 与 `/metrics`），同时对话/配置/模型管理接口仍需 Bearer Key（默认内网占位 Key `sk-strata-t10-secret`；若服务暴露公网请务必修改并禁止无认证暴露 Docker API 端口）。

> 当前所在分支：**`k8v4`** — K8V4 主力分支（已预置 `docker-compose.yaml` [512K]、`docker-compose.464k-3agents.yaml` [464K+3Agent] 及对应 `hostmount` `-v` 挂载模板）。

---

<!-- UPSTREAM_README_START -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.31-windows-x64-setup.exe` · `Strata-0.2.31-linux-x86_64.AppImage` · `Strata-0.2.31-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

