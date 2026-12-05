#!/bin/bash
# SM75 dev 容器：标准基准线（2026-12-05 stable 镜像）的根文件系统 + 我们自己编出来的 R4 二进制。
#
# 与 Scripts/sm75-run-stable-20261205.sh 的差别只有三处，且都可回退：
#   1. 二进制用 bind-mount 覆盖 /usr/local/bin/gRPCServerCLI，指向 $BIN（默认 /home/tom/sm75-out/gRPCServerCLI.r4），
#      不动镜像，也不动已冻结的 drawthings-sm75-stable-20261205。
#   2. DT_TEXT_CACHE 默认 1（配合 TextConditioningCache 的 pending 丢弃修复），打开日志 DT_TEXT_CACHE_LOG=1。
#   3. 名字是 dt-r4，不是 stable —— 这是优化验证容器。
#
# 用法：
#   bash Scripts/sm75-run-r4-dev.sh                 # 起服务，等 7859
#   TEXT_CACHE=0 bash Scripts/sm75-run-r4-dev.sh     # A/B：关文本缓存，其余不变
#   CONV_PROF=1 bash Scripts/sm75-run-r4-dev.sh      # 打开逐层卷积探针（写 [CONV-PROF]）
#   CONV_ALGO=winograd bash Scripts/sm75-run-r4-dev.sh   # decode 的 cuDNN kernel A/B
set -u
NAME=${NAME:-dt-r4}
IMG=${IMG:-drawthings-sm75-20261205:stable}
BIN=${BIN:-/home/tom/sm75-out/gRPCServerCLI.r4}
TEXT_CACHE=${TEXT_CACHE:-1}
[ -f "$BIN" ] || { echo "缺二进制 $BIN"; exit 2; }

EXTRA=()
[ "$TEXT_CACHE" = "1" ] && EXTRA+=(-e DT_TEXT_CACHE=1 -e DT_TEXT_CACHE_LOG=1) || EXTRA+=(-e DT_TEXT_CACHE=0)
[ "${CONV_PROF:-0}" = "1" ] && EXTRA+=(-e CCV_CONV_PROF=1)
[ -n "${CONV_ALGO:-}" ] && EXTRA+=(-e CCV_CONV_ALGO="$CONV_ALGO")
[ -n "${TEXT_TTL:-}" ] && EXTRA+=(-e DT_TEXT_CACHE_TTL="$TEXT_TTL")

docker rm -f "$NAME" >/dev/null 2>&1
docker run -d --name "$NAME" --memory=40g --network host --gpus all \
  -v /home/tom/Documents/DrawThings/Models:/grpc-models \
  -v "$BIN":/usr/local/bin/gRPCServerCLI:ro \
  -e LD_LIBRARY_PATH=/usr/local/swift/usr/lib:/usr/local/swift/usr/lib/swift/linux/:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu \
  -e CCV_READ_STRICT=0 -e CCV_VRAM_HARD=1 -e CCV_VRAM_HARD_MB=10200 \
  -e CCV_GEMM_INT8=1 -e CCV_PARAM_BUDGET=1 -e CCV_PARAM_INT8=1 \
  -e CCV_VRAM_RESERVE_MB=1024 -e WEIGHTS_CACHE=9 \
  -e DT_MODEL_DIRS=/grpc-models -e DT_WEIGHT_PREFETCH=0 -e DT_DIT_OFFLOAD_ALL=0 \
  -e DT_TRACE_RESIDENCY=1 -e DT_QWEN_VAE_CONCURRENCY=4 -e DT_QWEN_VAE_FLASH=1 \
  "${EXTRA[@]}" \
  --entrypoint /usr/local/bin/gRPCServerCLI "$IMG" \
  /grpc-models --model-browser --no-seedvr2-downscale --no-tls --fread-preferred >/dev/null

for i in $(seq 1 40); do
  (exec 3<>/dev/tcp/127.0.0.1/7859) 2>/dev/null && { exec 3<&-; exec 3>&-; break; }
  sleep 1
done
docker ps --filter "name=$NAME" --format "{{.Names}} | {{.Image}} | {{.Status}}"
echo "看日志：docker logs -f $NAME 2>&1 | grep -E 'TEXT-CACHE|WFCACHE|VRAM-STOP|I8-RESIDENT|CONV-ALGO|perf'"
