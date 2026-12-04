# SM75 (RTX 2080 Ti) 稳定快照 2026-12-05

## 交付物

| 项 | 值 |
|---|---|
| 镜像 | `drawthings-sm75-20261205:stable` = `:latest`，image id `613ef90d9a26`，13.8GB |
| 容器 | `drawthings-sm75-stable-20261205`（冻结，勿改；实验请起新的日期容器） |
| 启动脚本 | `/home/tom/run-stable-20261205.sh`（同 `Scripts/sm75-run-stable-20261205.sh`） |
| 二进制 | `/usr/local/bin/gRPCServerCLI`，md5 `fe2f34782c094618e873289a907b9b54`，268605256 B |
| ccv | 分支 `sm75-20261205`，commit `8a3c23133ec5c0d11c11f68ca233d58299b1ad7d`（父提交 `b186cd326`） |
| 端口 | host 网络，7859 |

镜像内的二进制是烘焙进去的，不依赖宿主挂载；只要不改容器，重启机器后跑一次
`bash /home/tom/run-stable-20261205.sh` 即可恢复同一份产物。

## 本轮改动（相对上一个 stable `drawthings-sm75-20261128:stable` = dd40686aeaac）

1. ccv `convolution/gpu`：3x3 stride-1 fp16 conv 默认改 `IMPLICIT_PRECOMP_GEMM`。
   cuDNN v7 启发式（requestedAlgoCount=1）对 qwen VAE decoder 返回 `IMPLICIT_GEMM`，
   512x768 一次解码 46 个 conv 合计 2252ms，约 0.8 TFLOPS（SM75 fp16 峰值的 1.5%）；
   换 precomp 后 176ms（12.8x），workspace 约 5MB（winograd 要 140MB 且只到 670ms）。
   `CCV_CONV_ALGO` 仍可覆盖：none / implicit / winograd / precomp / auto8 / fft。
2. ccv `convolution/gpu`：`CCV_CONV_PROF=1` 逐 conv 计时探针（cudaEvent 包
   cudnnConvolutionForward，打印形状/算法/耗时），默认不启用。
3. ccv `io`：q8 的 8i-rowwise QX 张量按字节 `cudaMemcpy` 直拷到显存，不再按 fp16 量化。
4. Swift：未注册 LoRA 的 version 兜底修复（4 处 `LoRAConfiguration` 构造），
   qwen VAE flash 默认开 + `maxConcurrency` 4。
5. WORKSPACE / WORKSPACE.linux 的 ccv pin 从 `b186cd326` 提到 `8a3c23133`；
   用该 pin 重新完整编译，得到的二进制与本轮验证过的二进制 md5 完全一致。

`patches/ccv-sm75-precomp-conv-20261205.patch` 是 `b186cd326..8a3c23133` 的快照，
便于在拿不到本机 gitmirror 的环境里回放 ccv 侧改动。

## 稳定性：DT_TEXT_CACHE=0 是必须的

第一次冻结时沿用了实验环境的 `DT_TEXT_CACHE=1`，跑完两轮生成后容器在空闲态
`Exited (139)`：日志是
`[VRAM-STOP] site=workspace net=4MB reclaim=0MB used=11263MB->11267MB free=0MB cap=10200MB`
后 abort。原因是文本塔（qwen2.5-vl 7b q8p，约 8.7GB）留在显存里，加上 i4x 权重和
激活把 11264MB 吃干，free 归零后下一个 4MB workspace 请求直接触发硬闸门。

稳定配置改成 `DT_TEXT_CACHE=0`（文本塔算完即释放，每请求重新加载）：
连续三轮 1024x1024 + LoRA + 参考图 = 36.4s（冷）/ 29.5s / 29.0s，容器存活，
无 VRAM-STOP，出图逐像素一致。代价约 3s/请求，换来的是不再自杀。

## 实测（冻结镜像，热态）

| 场景 | 采样 | 解码 | 总计 |
|---|---|---|---|
| qwen image 2.1 turbo i4x，8 步，1024x1024，LoRA + 参考图 | 20.88s | 8.97s | 29.0s（DT_TEXT_CACHE=0，冷启 36.4s） |
| 同上 512x768 | 15.95s | 6.72s | 28.0s |
| qwen image edit 2509 q6p + lightning 8 步，1024x1024 | 37.8s | 2.3s | 67.8s（DiT 装载 29.8s） |

目标 1（≤35s）达成；目标 2（≤60s）未达成，缺口在 2509 的 16.7GB 权重每请求重载 29.8s。

## 已知未做

- int8 conv：conv 总耗时已到 176ms 量级，收益可忽略，未做。
- int8 GEMM：i4x 是 4-bit、2509 是 6-bit palette，Turing 无 int4 tensor core，
  现有 W8A8 路径（0x600/0x800/0x900）未命中，日志里只有 INT8-COPY 没有 INT8-GEMM。
- 2511 lightning LoRA 仍未生效（`LoRADense` 前缀不匹配），8 步 LoRA 目前对 2511 是空跑。
- DiT 跨请求常驻未做（做了可让 2509 热态进 40s 内）。
