#!/bin/bash
# Frozen SM75 stable deployment, 2026-12-05.
# image drawthings-sm75-20261205:stable (613ef90d9a26), binary md5 fe2f34782c094618e873289a907b9b54
# ccv sm75-20261205 commit 8a3c23133ec5c0d11c11f68ca233d58299b1ad7d, WORKSPACE pin bumped to it.
# Do not edit this container; start a new dated one for experiments.
set -u
NAME=${NAME:-drawthings-sm75-stable-20261205}
IMG=drawthings-sm75-20261205:stable
docker rm -f "$NAME" >/dev/null 2>&1
docker run -d --name "$NAME" --memory=40g --network host --gpus all -v /home/tom/Documents/DrawThings/Models:/grpc-models -e LD_LIBRARY_PATH=/usr/local/swift/usr/lib:/usr/local/swift/usr/lib/swift/linux/:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu -e CCV_READ_STRICT=0 -e CCV_VRAM_HARD=1 -e CCV_VRAM_HARD_MB=10200 -e CCV_GEMM_INT8=1 -e CCV_PARAM_BUDGET=1 -e CCV_PARAM_INT8=1 -e CCV_VRAM_RESERVE_MB=1024 -e WEIGHTS_CACHE=9 -e DT_TEXT_CACHE=0 -e DT_MODEL_DIRS=/grpc-models -e DT_WEIGHT_PREFETCH=0 -e DT_DIT_OFFLOAD_ALL=0 -e DT_TRACE_RESIDENCY=1 -e DT_QWEN_VAE_CONCURRENCY=4 -e DT_QWEN_VAE_FLASH=1 --entrypoint /usr/local/bin/gRPCServerCLI "$IMG" /grpc-models --model-browser --no-seedvr2-downscale --no-tls --fread-preferred >/dev/null
for i in $(seq 1 40); do (exec 3<>/dev/tcp/127.0.0.1/7859) 2>/dev/null && { exec 3<&-; exec 3>&-; break; }; sleep 1; done
docker ps --filter "name=$NAME" --format "{{.Names}} | {{.Image}} | {{.Status}}"
