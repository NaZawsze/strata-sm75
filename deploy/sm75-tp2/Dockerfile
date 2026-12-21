# Multi-variant Strata v0.2.31 + sm75 TP2 optimized split engine (K8V4 / K8V8)
# Build context expects:
#   strata-split-2-sm75                  (compiled from engine/src/split/src with STRATA_SPLIT_ARCH=75, CARDS=2)
#   terminal/strata_control/*.py         (from this repo)
#   terminal/strata_cli/launch/runner.py (from this repo)
#   terminal/serve/server.py             (from this repo)
FROM ghcr.io/niko1221/strata:0.2.31-cuda13

ARG FNX_KV_DEFAULT=k8v4
ENV FNX_KV=${FNX_KV_DEFAULT} \
    FNX_KV_TIGHT=1 \
    FNX_PF_ROWS=3072 \
    FNX_PF_PASS=2 \
    FNX_ONEHOP=2 \
    FNX_PEER=0 \
    FNX_ARENA=0 \
    FNX_EXPERT_RAM_GIB=off \
    FNX_DRAFT_ADAPT=1 \
    FNX_DRAFT_DYN=1 \
    FNX_DRAFT_PROBE=16 \
    STRATA_MTP_K=6 \
    STRATA_MTP_LOOKUP=15

COPY terminal/strata_control/split_engine.py /opt/strata/terminal/strata_control/split_engine.py
COPY terminal/strata_control/qwen4_family.py /opt/strata/terminal/strata_control/qwen4_family.py
COPY terminal/strata_control/vision_reader.py /opt/strata/terminal/strata_control/vision_reader.py
COPY terminal/strata_cli/launch/runner.py /opt/strata/terminal/strata_cli/launch/runner.py
COPY terminal/serve/server.py /opt/strata/terminal/serve/server.py
COPY strata-split-2-sm75 /opt/strata/components/shapes/q4_lite/engine/0.1.79-linux-x86_64-cuda-cuda13/strata-split-2-sm75

RUN chmod +x /opt/strata/components/shapes/q4_lite/engine/0.1.79-linux-x86_64-cuda-cuda13/strata-split-2-sm75
