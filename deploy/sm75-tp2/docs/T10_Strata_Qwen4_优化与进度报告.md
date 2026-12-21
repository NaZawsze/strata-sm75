# 双路 Tesla T10 / Strata Qwen4-35B-A3B 优化与进度报告

**主机**：`10.20.11.8`（当前开机在线，`strata_qwen4_tp` 已配置开机自启动并健康运行中）  
**生产服务**：`http://10.20.11.8:8002` · **更新时间**：2026-12-21  
**开源发布**：GitHub [`NaZawsze/strata-sm75`](https://github.com/NaZawsze/strata-sm75)（`main` / `k8v4` / `k8v8` 分支，Release `v0.2.31-sm75`）· Docker Hub `nazawsze/strata-sm75`

> 注：同目录 `T10_DFlash2_交接状态报告.md` 与 `T10_DFlash2_问题与处置记录.md` 为 2026-10 早期 `llama.cpp v0.6.0 / Qwen3.8-27B` 阶段记录；当前已全面迁移至 **Strata `0.2.31` 前端 + 自研双卡 `sm75` TP2 split 优化引擎（`K8V4` 500K + MTP + GPU Q8 视觉）** 运行 `Qwen4-35B-A3B-UD-IQ4_XS`。

---

## 适用范围与兼容性边界（务必先看）

| 维度 | 当前实际验证（100% 实测通过） | 代码理论支持（兼容未逐一压测） | 明确不支持（切勿混用） |
|---|---|---|---|
| **GPU 硬件** | **双卡 `Tesla T10 16GB`**（`sm_75`，32 GB 总显存，主机 32 GB RAM + 16 GB SSD Swap，PCIe x8 host-ring） | 其它**恰好 2 张** NVIDIA Turing **`sm_75`** GPU 且总显存 ≥ 32 GB（如 `2× Tesla T4 16GB`、`2× Quadro RTX 5000/6000/8000`、`2× RTX 2080 Ti 22GB 魔改版`） | 单卡、3/4/8 卡；非 `sm_75` 架构（Ampere `sm_86`、Ada `sm_89`、Blackwell `sm_120` 等，二进制编译参数硬绑定 `STRATA_SPLIT_ARCH=75, CARDS=2`）；双卡总显存 < 24 GB（如标准 `2× 2080 Ti 11GB` 放不下全量专家+长上下文） |
| **模型架构** | **`Qwen4-35B-A3B`**（`NL=40 + MTP`, `256` 专家 `top-8`, `N=2048, FF=512`） | 同几何微调衍生版（如 Qwen4-35B-A3B Abliterated 等完全同结构 GGUF） | `Qwen3.8-Flash-Next`（48层/512专家）、`Qwen3.8-27B` Dense 等其它几何模型（`model.hpp` 与 `split_engine.py` 已硬编码 `40层/256专家`） |
| **量化格式** | **`UD-IQ4_XS`**（全量 256 专家常驻显存，含视觉 `mmproj-Q8_0.gguf` + `trunk40-UD-IQ4_XS.gguf` 与 `mtp-rt`；`Step 5b` 寄存器 PRMT 解量化重点针对 `T_IQ4_XS` 调优） | `IQ2_S`、`IQ3_XXS`、`IQ3_S`、`Q2_0`、`IQ4_NL`、`Q4_0`、`Q4_K`、`Q5_K`、`Q5_1`、`Q8_0`（源码 `EXPERT_TYPES` 与内核均支持；在 32 GB 总显存双卡上，高于 `IQ4_XS` 的码率通常放不下全量专家） | `.strata` 私有专有格式（仅支持 GGUF）、未在 `EXPERT_TYPES` 中的其它量化格式 |

> 一句话总结：**当前成品二进制与镜像专门面向“双卡 Turing `sm_75`（≥32 GB 总显存）+ `Qwen4-35B-A3B`”**；并非只硬编码支持 `UD-IQ4_XS` 一款量化（代码兼容 `IQ2_S~Q8_0` 等多种 GGUF 专家量化），但在 32 GB 双卡 T10 上只有 `UD-IQ4_XS` 级别体积能在全量专家常驻显存的同时留出 384K～500K 上下文空间，且当前端到端速度与正确性仅针对 **`2× T10 + Qwen4-35B-A3B-UD-IQ4_XS`** 做过完整实测。

---

## 一、生产部署与 Compose 文件位置

| 项目 | 位置 / 当前值 | 说明 |
|---|---|---|
| **现役生产 Compose（`0.2.31` + 优化引擎）** | `/data/t10llm/apps/strata-tp/compose-0.2.31/docker-compose.k8v4-500k.yaml` | `restart: unless-stopped`，端口 `8002:8080`，镜像 `ghcr.io/niko1221/strata:0.2.31-cuda13` |
| **现役前端 Patch 目录** | `/data/t10llm/apps/strata-tp/patch-0.2.31/` | `split_engine.py`、`runner.py`、`qwen4_family.py`、`vision_reader.py`、`server.py`（已放开只读监控 `/metrics` 免密，原版备份 `.bak-pre-open-metrics`） |
| **现役运行配置 JSON** | `/data/t10llm/apps/strata/data/install/strata-qwen4-k8v4-500k-0.2.31.json` | `K8V4`（K `int8` + V `q4_0`），`max_context=524288`，`cache=10240 MiB`（`16 GiB` SSD Swap `/data/swapfile` + `vm.swappiness=10` 兜底），`FNX_PF_ROWS=3072`，`--spec 6`，`FNX_DRAFT_DYN=1`，`FNX_DRAFT_PROBE=16` |
| **现役优化引擎二进制（Step 1–5 终版）** | `/data/t10llm/apps/strata-tp/bin/strata-split-2-sm75-k8v4-opt` | `sha256: dfa6165d186c56e4...`（容器内挂载到 `0.1.79.../strata-split-2-sm75`；Step 4 备份 `.bak-step4`） |
| **`0.2.27` 原版回滚 Compose** | `/data/t10llm/apps/strata-tp/compose/docker-compose.yaml` -> `docker-compose.k8v4-500k.yaml` | 完整保留未改，可随时一键回滚 |
| **`0.2.27` 原版引擎备份** | `/data/t10llm/apps/strata-tp/bin/strata-split-2-sm75-k8v4` | `sha256: 53ea849c6ff6fce0...` |
| **引擎源码与改前备份** | `/data/t10llm/build/strata-qwen4-sm75-k8v4/src/engine/src/split/src/` | 原版 tar 备份：`/data/t10llm/build/strata-qwen4-sm75-k8v4-src-orig-20261215.tgz` |
| **隔离测试目录（`8003`）** | `/data/t10llm/apps/strata-test-opt/`、`compose/docker-compose.opt-test.yaml` | 输出 JSON 位于 `/data/t10llm/apps/strata-test-opt/out/` |
| **开机自启动配置** | `/etc/systemd/system/strata-qwen4-prod.service`（`enabled`） | 依赖 `docker.service` 与 `nvidia-power-limit.service`（`-pm 1` / `-pl 150`），重启自动拉起 `0.2.31` 最终 `8002` 服务；无旧版自启冲突 |
| **最终生产实测资源状态** | 显存 `15839 (free 100 MiB)` / `14899 (free 1040 MiB)`；可用 RAM `14535 MiB` | `healthy`，`/health` OK、`/v1/models` `200`、Web `/` `200` |

---

## 二、已实施的全部优化（Step 1 – Step 5：Prefill + MTP Decode 联合无损优化）

前置修复：排查发现构建树源码残留未部署的 `MTP 256K` 窗口实验（独立 `mtp_pool`、`MTP_KV_POS=262144`），与线上全量 500K MTP 生产二进制不一致；先回退该实验使主 KV pool 恢复全量 `KVP_SLOTS`（`engine.cu`, `kernels.hpp`, `prefill.cu`），并加入环境变量门控的 `FNX_PF_PROF=1` 细粒度阶段剖析（生产默认关闭零开销）。

1. **Step 1 — QSA 一次性采样 Top-K 选择（`qsa.cuh`）**
   - 将 `k_idx_select` 4 轮 radix 全量多遍扫描改为类似上游 Turing 的采样 Top-K 选择。
   - `376K` 下 `qsa_pick` 从 `33,630.2 ms` 降至 `10,472.7 ms`（**-68.9%**）。
2. **Step 2 / 2b — 双卡分工 QSA Selection + `yidx` 缓冲复用（`qsa.cuh`, `kernels.cu`, `prefill.cu`）**
   - 消除两卡在每个 QSA attention 层重复计算完全相同 scores 与 selection 的 2 倍冗余：按行在 GPU0/GPU1 间对半切分 `qsa_score + qsa_pick` 后互换选中结果。
   - Step 2b 复用 `yidx` 缓冲，将每卡 `prefill buffers` 重新压回 **`683 MiB`**，恢复 `101 / 1041 MiB` 显存安全余量。
   - `376K` 下 `qsa_score` 从 `34,798.7 ms` 降至 `17,423.2 ms`（**-49.9%**），`qsa_pick` 再降至 `6,351.2 ms`。
3. **Step 3a — `4x64` 合并访存重构 `k_idx_score_tc`（`qsa.cuh`）**
   - 优化 QSA 打分内核的访存合并布局；`376K` 下 `qsa_score` 再降至 `9,674.1 ms`（较基线累计 **-72.1%**），长 prefill 正式反超 `0.2.31` stock。
4. **Step 3b — `k_pf_attn` 精确 `m8n32k16` WMMA + `__ldg` 拆分 + `carveout=100`（`attn_prompt.cuh`, `kernels.cu`）**
   - 针对 `ATT_QPK=8` 改用 `wmma m8n32k16` 消除原 16-row tile 的 50% 行浪费，共享内存 `AP_SMEM` 由 `42.44 KiB` 降至 **`30,176 B`**，达成 **2 CTAs/SM**；
   - 同步修复 `load_v_raw` 在 `g.k8v4` 下绕过 `block_q4_0::d` 隐式 `__half -> uint16_t` 转换导致的 `ring error 2`（在 `deq_place` 按位匹配原版与 `decode`，零改动 `decode` 路径）。
   - `376K` 下 `att_compute` 从 `32,352.4 ms` 降至 **`15,070.0 ms`**（**-53.4%**）。
5. **Step 4 — GDN `GCH_CH=16` 消除局部栈溢出 + `k_q8s_f16` 向量化（`gdn_prompt.cuh`, `kernels.cu`, `pf_common.cuh`）**
   - 剖析发现 `k_gdn_ch_rec` 占用 `REG:255` 且产生 `344 B` 本地栈溢出（大量 `STL`），同时 `58 KB` SMEM 仅允许 `1 CTA/SM`；将 Turing `sm_75` 路径的 `GCH_CH` 调整为 `16`（线程行步长 `RP=1`，SMEM 降至 **`~31 KB`** 实现 **`2 CTAs/SM` 且零栈溢出**；单内核微基准 `7.994 -> 4.183 ms` = **1.91x**，相对误差 `2.62e-07`）；`376K` 全流程 `gdn_core` 从 `23,239.7 ms` 降至 **`15,516.3 ms`**（**-33.2%**）。
   - `k_q8s_f16` 改为对齐路径 8 元素 `uint2` 读 + `uint4` 写（微基准 **1.64x**，位级 `bit_diff=0`）。
6. **Step 5a — MTP 自适应投机链动态耗时校准（`session.cpp` + `STRATA_MTP_K=6, FNX_DRAFT_DYN=1, FNX_DRAFT_PROBE=16`）**
   - 实测发现原 `session.cpp` 硬编码的 `ROUND_MS=11.2 / DRAFT_ROW_MS=1.3 / DRAFT_CALL_MS=0.65`（`1.95 ms/step`）与双路 T10 实测（短上下文基础轮耗时 `~9.2 ms`，每增加 1 个草稿步实际开销 `~2.70 ms`）偏离较大，且每 4 步探测一次 `k+1` 过于频繁、先验对 `d3/d4` 过高（0.7）。
   - 改用实时 EMA 校准 `round_ms_est` 与 `draft_call_ms_est`（自适应覆盖短上下文与 426K 长上下文）、探测间隔改为 `1/16`、从 `k=2` 起步衰减先验，同时放宽 `K=6`（`--lookup 15` 保留）。
   - 隔离 4 负载综合套件由 `170.94` 提升至 **`176.84 tok/s`**（`8002` 终验 **`173.70 tok/s`**, `bench-0231` 短 decode **`175.7 tok/s`**，`426K 180-tok` decode 升至 **`116.3 tok/s`**，接受率 `87.1%`）。
7. **Step 5b — `moe_mma_iq.cuh` `T_IQ4_XS` 合并加载与寄存器 PRMT 解量化（`moe_mma_iq.cuh`）**
   - `ffn_gate_exps` 与 `ffn_up_exps`（40 层全量共 80 次路由专家矩阵乘）均为 `T_IQ4_XS`；原 `MmTile<T_IQ4_XS>` 使用 12 次 `mq_ld16` 与 32 次全局内存 `kvalues_iq4nl[...]` 查表。
   - 改为 3 次 8 字节 `uint2` 合并加载 + 纯寄存器 `__byte_perm`（`mq_iq4nl_prmt_s8`）四字表映射 + `uint4` 零填充（`mq_zero32`），零查表访存冲突且保持 **位级 `max_diff = 0`**。
   - T10 独立 `k_moe_mma` 微基准（`3072` tokens）：`3.094 ms -> 1.354 ms`（**2.29x**）；`32K` 端到端升至 **`3,494.3 tok/s`**、`128K` 升至 **`3,401.3 tok/s`**、`376K` 升至 **`3,152.1 tok/s`**、`488K` 突破 3K 达 **`3,006.3 tok/s`**（零新增显存）。

### 已验证但放弃的负收益/不兼容项
- `FNX_PF_MOE_Q8=1`（INT8 `__dp4a` 路由 MoE 开关）：隔离 `8003` 实测 `32K` 暴跌至 `1,265 tok/s`（`22.71s`）、`128K` 跌至 `1,225 tok/s`（`93.57s`），且每卡多占 `16 MiB` 显存，已关闭并排除。
- 定制融合 `Q8_0 -> f16` WMMA GEMM：T10 微基准 `[2048×2048]×[2048×3072]` 实测 `k_q8s_f16 (0.040 ms) + cublasGemmEx (0.547 ms) = 0.586 ms`，而融合 WMMA 需要 `1.833 ms`（慢 `3.1x`），确认现成 cuBLAS 路径已近峰值，未集成。
- `moe_mma.cuh` 替换为 Turing `mma.sync.aligned.m16n8k8`：在真实不均等 `BigJob` 分布下 `376K moe_expert` 反而由 `27.4s` 慢至 `35.2s`，已完整回退至原 `HMMA.884`。
- `FNX_PF_HCSPLIT_MIN=2 + FNX_PF_HCSPLIT_F16=1`：实测 `32K/128K` 更慢（`3,232 / 3,200 tok/s`）且 `needle=False`，已放弃。
- `FNX_PFX_GDN_TC=1` / `FNX_PFX_ATTN_I8=1`：需要 `sm_80+`（`97.8 KB` 共享内存），硬件不支持 `sm_75` Tesla T10。

---

## 三、横向性能对比表（含最终生产实测）

> **实测机配置**：ASUS X99-WS/IPMI（开 `Above 4G Decoding`）、Xeon E5-2643 v4（6C/12T）、32 GB DDR4-2400 双通道（`30,974 MiB`）+ `16 GiB` SSD Swap、`2× Tesla T10 16GB`（`sm_75`, `150 W`/卡, 实测 `PCIe Gen3 x8`）、NVIDIA 驱动 `610.57.04` / CUDA 13；模型 `Qwen4-35B-A3B-UD-IQ4_XS` + `mtp-rt` + `mmproj-Q8_0.gguf`。

| 版本 / 配置 | 短 decode (engine) | 32K prefill (`28,712 tok`) | 128K prefill (`114,597 tok`) | 376K prefill (`375,870 tok`) | 426K prefill (`~425,993 tok`) | 488K prefill (`~487,985 tok`) | 426K 长 decode (180 tok) | 最低可用 RAM / Cache |
|---|---|---|---|---|---|---|---|---|
| `0.2.27` 原生产（初版 TP2 基线） | **176.5 / 169.0 / 179.4** | 2,720.1 (`10.65s`) | 2,528.4 (`45.58s`) | 1,874.0 (`201.17s`) | 1,761.5 (`244.0s`) | 1,651.6 (`296.11s`) | **112.4** (`114/149`) | `8516 / 5836 MiB` (开 4G) |
| **`0.2.31` 官方原生（未改动 `layer split`）** | 127.3 / 119.8 (`-28%~-29%`) | 2,344.2 (`12.37s`) | 2,671.8 (`43.10s`) | 2,371.2 (`158.97s`) | 2,296.8 (`187.59s`) | 2,181.7 (`216.66s`) | 105.2 | **`1363 / 1321 MiB`** (被迫关) |
| `Step 1` (`prof=1`) | 178.7 | 2,613.2 (`11.09s`) | 2,472.2 (`46.62s`) | 2,118.8 (`178.02s`) | — | — | — | 正常 (开 4G) |
| `Step 2` (`prof=1`) | 179.8 | 2,724.7 (`10.64s`) | 2,632.4 (`43.79s`) | 2,406.5 (`156.78s`) | — | — | — | 正常 (开 4G) |
| `Step 3a` (`prof=1`) | 172.9 | 2,752.2 (`10.53s`) | 2,689.5 (`42.84s`) | 2,531.7 (`149.07s`) | — | — | — | 正常 (开 4G) |
| `Step 3b` (`0.2.31`, 净) | 175.4 (`8003`) / 174.6 (`8002`) | 3,113.3 (`9.32s`) | 3,045.9 (`37.89s`) | 2,842.0 (`132.85s`) | 2,791.6 (`154.85s`) | 2,714.3 | 108.7 (`112/152`) | `14172 / 13407 MiB` (开 4G) |
| `Step 4 + 0.2.31`（阶段基线） | 168.7 (`approx 169.5`, `ttft 0.224s`) | 3,315.1 (`8.66s`) | 3,237.1 (`35.40s`) | 3,008.6 (`124.93s`) | 2,922.2 (`147.96s`) | 2,866.6 (`170.89s`) | 109.3 (`113/153`) | `14470 MiB` (开 4G) |
| **`Step 5 + 0.2.31 最终上线 (8002)`** | **175.7** (`approx 176.6`, `ttft 0.147s`) | **3,494.3** (`8.22s`) | **3,401.3** (`33.69s`) | **3,152.1** (`119.24s`) | **3,102.3** (`136.25s`) | **3,006.3** (`160.97s`) | **116.3** (`115/132`) | **`14535 MiB`** (开 4G) |

- **最终提速幅度（对比原 `0.2.27` 生产）**：32K **+28.5%**、128K **+34.5%**、376K **+68.2%**、426K **+76.1%**（总耗时 `244.0s -> 138.39s`）、488K **+82.0%**（总耗时从 `296.11s` 降至 `161.63s`，节省 **134.5 秒**）；426K 长 decode 从 `112.4` 升至 **`116.3 tok/s`**（短 decode `bench-0231` **`175.7`**, 4 负载汇总 **`173.70 tok/s`**）。
- **对比 `0.2.31` Stock**：32K **+49.1%**、128K **+27.3%**、376K **+32.9%**、426K **+35.1%**、488K **+37.8%**，短 decode 领先 **+38%～+47%**，可用 RAM 充裕且保留 `4096 MiB` conversation cache。
- **正确性与视觉验证**：32K / 128K / 376K / 426K / 488K 全部命中 `ZX-9173`；视觉识图 `1.48s` 返回「图片里有一个蓝色的圆形。」（`blue_ok=true`, `circle_ok=true`）。

### 376K `pf_prof` 阶段耗时演进（Card 0，63 passes）

| 阶段 | Base (`0.2.27`) | Step 1 | Step 2 | Step 3a | Step 3b | Step 4 (`918b354d`) | 相对 Base 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qsa_score` | 34,724.0 ms | 34,798.7 ms | 17,423.2 ms | 9,674.1 ms | 9,697.0 ms | **9,789.1 ms** | **-71.8%** |
| `qsa_pick` | 33,630.2 ms | 10,472.7 ms | 6,351.2 ms | 6,196.3 ms | 6,207.8 ms | **6,362.0 ms** | **-81.1%** |
| `att_compute` | 32,069.1 ms | 32,076.4 ms | 32,260.8 ms | 32,352.4 ms | 15,070.0 ms | **15,201.0 ms** | **-52.6%** |
| `gdn_core` | 23,186.9 ms | 23,112.9 ms | 23,164.9 ms | 23,177.5 ms | 23,239.7 ms | **15,516.3 ms** | **-33.1%** |
| `moe_expert` | 27,347.6 ms | 27,275.7 ms | 27,345.4 ms | 27,358.6 ms | 27,392.6 ms | 27,637.3 ms | ~持平 (22.3%) |
| `hc_read + ffn_hc` | 22,844.7 ms | 22,844.8 ms | 22,865.5 ms | 22,862.4 ms | 22,865.7 ms | 22,760.7 ms | ~持平 (18.3%) |
| **总 `gpu_sum`** | **199,958.2 ms** | **176,887.8 ms** | **155,674.9 ms** | **147,960.8 ms** | **130,768.4 ms** | **123,796.5 ms** | **-38.1%** |

---

## 四、开机自启动与剩余可优化空间评估

### 1. 开机自启动检查清单（均已 `enabled` 且无旧版冲突）
- `docker.service`、`containerd.service`：`enabled`。
- `nvidia-power-limit.service`：`enabled`（开机设置 `nvidia-smi -pm 1` 与 `-pl 150`）。
- `/etc/systemd/system/strata-qwen4-prod.service`：`enabled`（在 `docker.service` 与 `nvidia-power-limit.service` 之后幂等启动 `/data/t10llm/apps/strata-tp/compose-0.2.31/docker-compose.k8v4-500k.yaml`）。
- 生产容器 `strata_qwen4_tp` 已设为 `restart: unless-stopped`；历史容器 `llama_TP2_MTP_VL_UD` 已改为 `restart=no`，无 crontab 或 `0.2.27` 自启冲突。

### 2. Step 5b 之后实测剩余热点与可优化余地
基于 `Step 5b` 上线版本在 `8003` 实测 `pf_prof`（`18432` token 处 6144-row pass，Card 0 `gpu = 1741.5 ms`）：

| 阶段 / 路径 | 单 pass 耗时 / 占比 | 现状与可优化余地 |
|---|---:|---|
| **`hc_read + ffn_hc`** | `186.8 + 185.0 = 371.8 ms` (**21.3%**) | 当前第一热点；已接近 T10 GDDR6 物理带宽上限（`~300 GB/s` 跑近 90%）。`HCSPLIT` 已实测负优化且破坏 needle，`GPU0` 仅余 `100 MiB` 显存，暂无安全压榨空间。 |
| **`moe_expert`** | `339.2 ms` (**19.5%**) | `T_IQ4_XS`（80 次/层）已完成 `2.29x` 无损微调；剩余为 `HMMA.884` 算力消耗及已高度向量化的 `T_Q4_K`（`ffn_down_exps`）。强改 `half2` 查表虽有约 6.6% 速度差距但会引入 `max_diff=0.52` 误差，得不偿失。 |
| **`gdn_core` + `att_compute`** | `252.4 + 242.7 ms` (**28.4%**) | 均已压至 `2 CTAs/SM`（`GCH_CH=16` 零栈溢出、`m8n32k16` `30,176 B` SMEM）；更快的 `GDN_TC=1` / `ATTN_I8=1` 均需 `sm_80+`（97.8 KB SMEM），`sm_75` 硬件不支持。 |
| **`gdn_qkvz / out / att_wq / shared`** | 合计 `190.5 ms` (**10.9%**) | 已实测 `k_q8s_f16` + `cublasGemmEx`（~44 TFLOPS）快过定制融合 WMMA `3.1x`，无替换价值。 |
| **`qsa_pick` + `qsa_score`** | 18K 时 `85.4 + 21.5 ms` | 已削减 72%–81%；继续缩 `TS_CAP / TS_STRIDE` 有长上下文检索召回下降风险，属于非无损权衡。 |
| **长尾杂项（`router` / `ple` / `att_merge` / `ring`）** | `router 41.8 ms`、`ple 31.0 ms`、`wait_rf+ra 9.2 ms` | 跨卡 `host-ring`（`1154.9 ms`）已有 99% 与 GPU 计算重叠；纯软件微利仅剩 `router`（FP32 `cublasSgemm` 改 FP16 Tensor Core，`376K` 预计最多省 `~1–1.5s`，ROI <1%）。 |
| **Decode 侧** | 短 `175.7` / 426K `116.3 tok/s` | `engine_common.cu` 已启用 `CUDA Graph`（`win/batch/mtp_graphs`），量化点积为 `__dp4a` 原生 `qdot`，MTP 动态校准已投产，软件侧已基本无低挂果实。 |

### 3. 硬件与运维层后续提升项（零质量损失）
1. **PCIe Gen3 x8 → x16**（最明确）：`nvidia-smi` 实测双卡仍工作在 `Gen3 x8 / max x16`。按原排查计划（单卡独插 `x16_2`/`x16_3`、清洁金手指、清 CMOS/BIOS、核对其它 PCIe 槽位）恢复真 `x16` 后，跨卡 host-ring 与 host→GPU 上传带宽可翻倍。
2. **DDR4-2400 双通道 → 四通道**：`dmidecode` 实测目前仅插了 `DIMM_B1 / DIMM_D1`（2×16GB），`A1/C1` 空置；补齐两条同规格内存上四通道可提升 host-ring 与 CPU 侧 `embedding/PLE` 吞吐。
3. **运维安全加固**：`/etc/systemd/system/docker.service.d/override.conf` 当前暴露 `tcp://0.0.0.0:2375`（无认证 Docker API），确认无需远程控制后建议关闭或改绑 `127.0.0.1`。

---

## 五、回滚方法

如需退回原 `0.2.27` 生产环境：
```bash
docker compose -f /data/t10llm/apps/strata-tp/compose-0.2.31/docker-compose.k8v4-500k.yaml down
docker compose -f /data/t10llm/apps/strata-tp/compose/docker-compose.yaml up -d
```

---

## 六、 后续多 Agent 并发、K8V8 适配与开源打包（2026-12-17 ~ 12-21）

1. **多子代理并发重构（`K8V4 464K + 3 Agents`）**
   - 对比压测：`--batch 8`（`438,272` 上下文）实测 `1/2/4/6/8/10` 路短并发端到端总吞吐从 `118.3` 升至 `177.8 tok/s`（8 路纯并行阶段峰值约 `~300.8 tok/s`），但 7 条额外 lane 状态页占用近 `70K` 位置使实际 KV 池仅余 `422,400` tokens；当多个重上下文并发时触发频繁 `K/V pool short` 换页与 `1.44 GiB` Swap。
   - **针对性优化**：
     - 服务端缩减至 **`--batch 4`**（匹配 **1 主代理 + 3 子代理**），释放 4 条闲置 lane 与 `batch 5..8` CUDA Graph 显存后，将服务端共享 KV 池反哺扩充到 **`475,136`（`464K`，实得 `468,480` 可用 KV 位置，净增 `+46,080` tokens）**，加载剩余显存 **`187 / 1,127 MiB`**；
     - 客户端（Mac/Windows OpenCode、Mac ZCode）统一保留 `438,272`（`428K`）自动压缩上限、模型 ID 统一命名为 **`qwen4-35b-a3b-ud-iq4_xs_464k3agents`**，人为留出约 `4 万` tokens 防撞余量，并在 OpenCode 全局 `AGENTS.md` 限定单批最多 `3` 个子代理；
     - 将 `--conversation-cache-mib` 调优为 `8192`（配主机 `/data/swapfile` `16 GiB`, `vm.swappiness=10`）抑制 Swap 抖动；
     - 修复 `STRATA_ADMIT_SHORT_FIRST` 从无效的 `"1"` 改为 `"32768"`（配 `STRATA_ADMIT_MAX_WAIT_S=25`），使短 Prompt 子代理可优先于重上下文队列入场。
   - 实测效果：3 路重上下文（`62.2K + 98.9K + 102.1K`）同时跑出 `46.4 / 44.8 / 65.2 tok/s`（总 `199.5 tok/s`），0 次 `K/V pool short` 驱逐/拒绝。

2. **新增 `K8V8`（`FNX_KV=int8`，`384K`）高精度版本**
   - 同一自研 `strata-split-2-sm75-k8v4-opt` 二进制同时支持 `FNX_KV=int8`（K `int8` + V `int8`）与 `FNX_KV=k8v4`；新增 `strata-qwen4-k8v8-384k-0.2.31.json` 与 `docker-compose.k8v8-384k.yaml`（`393,216` 上下文）。
   - `8003` 隔离实测：`loaded in 47.7 s`，`K/V pool (int8) 393,600 positions free`，剩余显存 **`257 / 1,197 MiB`**；短解码 **`201.8 tok/s`**（流式 `203.2 tok/s`），`26,452` tokens prefill **`3,518.0 tok/s`** 并精确命中 `ZX-9173`。

3. **GitHub 开源与 Docker Hub 镜像打包发布**
   - GitHub：`https://github.com/NaZawsze/strata-sm75`（基于 `v0.2.31`，拆分为 `main` / `k8v4` / `k8v8` 分支；每个分支均提供 **成品镜像 Compose** 与 **基于官方 `0.2.31-cuda13` 的宿主机 `-v` 挂载 Compose**）；
   - Release：`v0.2.31-sm75` 提供 `62 MB` 预编译 `strata-split-2-sm75` 下载（`sha256: dfa6165d...`）；
   - Docker Hub：`nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v4`（及 `:latest`）与 `nazawsze/strata-sm75:0.2.31-cuda13-sm75-k8v8`。

---

## 七、 视觉模型 `Q8_0` 量化与部署注意事项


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
