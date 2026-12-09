# r21 1207-stable 钉版

> **2026-12-09 替换记录（当前钉版 = pass51a，代码提交 `cf07964`）**
> 本文件名 `gRPCServerCLI.r21-1207-stable` 的内容已由 pass51a 二进制替换：
> md5 `ebd3cf5a0c41b2e2b726522f369aef9c`（291,229,632 B），ccv 仍为 `e6d0977b7eb497ba2d332f674823ad6e710e1034`
> （pass45–51a 全部为 Swift 侧改动，未改 ccv），ms-r20 tag `1207-stable` 已移至本钉版文档提交；
> `r21-pass51a` tag 保留在 `cf07964` 作为代码锚点。
> 旧 pass42b 二进制（md5 `33fbe34e971d7c619b5772274fd50694`）备份在
> `/home/tom/sm75-out/gRPCServerCLI.r21-1207-stable.old-33fbe34e`。
> 本版固化两部分：pass45–49 累积（TextConditioningCache 图像条件指纹、KVLadder 诚实预算、
> MemoryGate 六档单调降级、auto 双参考 OOM 自动救回与纯 t2i 不回退）+ pass51a SeedVR2 放大链路修正
> （DiT latent 取请求目标分辨率、条件图全分辨率编码、分块按结果像素判定）。
> 验证：qwen 文生图 512×768 / 8 步暖态 19.21s（采样 9.07s、解码 0.89s），无回归；
> SeedVR2 3B q8p 四档输出尺寸均等于请求尺寸，边缘能量为双线性放大的 2.6–3.7 倍。
> 已知遗留（非本版引入）：zimage `--refs-only` shuffle 被静默忽略；flux1 dev q5p 彩色噪点。

> **2026-12-08 替换记录（历史钉版 = pass42b，已被 pass51a 取代）**
> 本文件名 `gRPCServerCLI.r21-1207-stable` 的内容已由 pass42b 二进制替换：
> md5 `33fbe34e971d7c619b5772274fd50694`（291,132,312 B），ccv 仍为 `e6d0977b7eb497ba2d332f674823ad6e710e1034`（pass42b 仅 Swift 侧改动，未改 ccv），
> ms-r20 tag `1207-stable` 已移至本钉版文档提交；`r21-pass42b` tag 保留在 `cd56e9a` 作为代码锚点。
> 旧 pass36 二进制（md5 `f07607db1dd97d826dcfc45085524556`）备份在
> `/home/tom/sm75-out/gRPCServerCLI.r21-1207-stable.old-f07607db`。
> pass42b 关键修复：二次调用崩溃请求边界确定性重置——`TextConditioningCache.resetForNewRequest()`
> 与 `ModelPreloader.releaseGPUResidencyForNewRequest()`（dGPU 守卫、`DT_RESET_GPU_BETWEEN_REQUESTS` 默认开、
> 不调 `weightsCache.removeAll()`）；i4x 双参考 1024×1536/8 连续 c3/c4/c5 全 rc0、目检合格，i8x 二次调用稳定。
> 备注：pass42c `-w16` 朴素跨请求暖缓存为负结果已回退；master HEAD `949d31e`（pass43a）为 opt-in 自适应窗口 +
> 请求结束清理的实验增量，stable 制品刻意冻结在 pass42b，待 i8x/edit2509 验证后再议移动。

> **2026-12-08 替换记录（历史钉版 = pass36，已被 pass42b 取代）**
> 本文件名 `gRPCServerCLI.r21-1207-stable` 的内容已由 pass36 二进制替换：
> md5 `f07607db1dd97d826dcfc45085524556`（291,109,968 B），ccv `e6d0977b7eb497ba2d332f674823ad6e710e1034`，
> ms-r20 tag `1207-stable` 已移至 pass36 文档提交（`r21-pass36` tag 保留在 `635bb7f` 作为历史锚点）。
> 旧 1207 二进制（md5 `8f9e9a4083cff5ab53ba7eb144b283b9`）备份在
> `/home/tom/sm75-out/gRPCServerCLI.r21-1207-stable.old-8f9e9a40`。
> pass36 关键修复：0x900 host 权重 DMA 暂存进 INT8 池（i8x INT8 512 0.83s/步，原 26.7s；
> 1024 2.38s/步且三连调无 OOM，原 173.7s + 二次调用崩溃）；auto 池 lookup 死锁修复；池 reserve 去重。
> 详见 `r21-pass36-INT8权重驻留修复报告.md`。

冻结时间：2026-12-09（设备 AGOE21-05252253 / WSL2 / RTX 2080 Ti 11GB sm75）

## 制品指纹

| 项 | 值 |
|---|---|
| 二进制 | `/home/tom/sm75-out/gRPCServerCLI.r21-1207-stable` |
| md5 | `ebd3cf5a0c41b2e2b726522f369aef9c`（pass51a，`cf07964`） |
| 大小 | 291,229,632 B |
| 运行镜像 | `dt-grpc-build-22.04:r21-1207-stable`（= `de4bb7f3444c`，cudnn 9.8.0.87 固化） |
| 镜像别名 | `drawthings-sm75:r21-1207-stable` |
| 源码仓 | `/home/tom/ms-r20`（git，tag `1207-stable` 指向本钉版文档提交；代码锚点 `r21-pass51a`=`cf07964`） |
| ccv 仓 | `/home/tom/ccv-r9h-rel`，branch/tag `ccv-1207-stable`，commit `e6d0977b7eb497ba2d332f674823ad6e710e1034` |
| WORKSPACE pin | `WORKSPACE` / `WORKSPACE.linux` 第 19 行 = `e6d0977b…`，remote `file:///home/tom/gitmirror/ccv.git` |
| Swift | swift 6.4.2（镜像 `dt-grpc-build-22.04:swift642` 内） |

## 启动档

| 用途 | 脚本 | GEMM |
|---|---|---|
| i4x / q8p / q6p / moss / flux3（足迹 < 5.5GB） | `run_grpc_server_r21_pass31.sh` | `CCV_GEMM_INT8=1`（QX 8I rowwise in-place） |
| i8x（6842MB）及更大足迹 | `run_grpc_server_r21_pass31.sh` / `run_grpc_server_r21_pass36.sh` | `CCV_GEMM_INT8=1`（pass36 起 INT8 可用） |
| i8x 回退档 | `run_grpc_server_r21_i8x_fp16.sh` | `CCV_GEMM_INT8=0` |

两档的 `BIN` 默认已指向 `gRPCServerCLI.r21-1207-stable`，`IMG` 默认已指向 `dt-grpc-build-22.04:r21-1207-stable`。

## 本版固化的内容

1. cudnn 9.8.0.87 固化进镜像（不再外挂 `/cudnn98` 与 `LD_LIBRARY_PATH`）。
2. auto tile 默认 overlap 6（96px 混合带），VO6 VAE 分块拼接，画质已人眼验收。
3. INT8 GEMM 的 QX 8I rowwise in-place 绑定（i4x 不解码、不填池，零权重搬运）。
4. TextConditioningCache 五处接线恢复（`DT_TEXT_CACHE` / `_TTL=180` / `_SLOTS=4`）。
5. 验收矩阵（9 步，seed 42，亚洲人像写真 prompt）：

| 模型 / 路径 | 512×768 | 768×1152 | 1024×1536 |
|---|---|---|---|
| i4x / INT8 | 6.87–7.16s | 11.42–11.49s | 19.96s |
| i8x / FP16 | 10.53–10.93s | 17.17–17.31s | 27.98–28.32s |

全部请求 `exit=0`；验收图 `shots/r21-pass35-oom-fix-20261207/`、`shots/r21-pass35-matrix-20261208/`。

## 已知边界

- i8x 不支持中途切 GEMM（图布局与权重解码格式在编译期固定，运行中切换会 SIGILL），必须靠启动档区分。
- i8x 走 FP16 需解码全量权重，比 i4x 慢 40~55%；下一轮目标是用 H256 反量化融合 GEMM 把这一段省掉。
- 部分 offload（per-step 搬权重）在 1024 上是负收益，本版未启用，后续也不要再打开。

---

## 2026-12-08 pass36 替换后的验收基线（seed 42，亚洲人像写真 prompt）

| 模型 / 路径 | 512×768 | 768×1152 | 1024×1536 |
|---|---|---|---|
| i4x / INT8 | 6.01s（6 步） | 9.71s（6 步） | 24.13s（9 步） |
| i8x / INT8 | **5.79s（6 步，0.83s/步）** | **9.35s（6 步，1.34s/步）** | **23.77–23.95s（9 步，2.38s/步），三连调 exit=0** |

- i8x 不再需要 FP16 退让档；`run_grpc_server_r21_pass31.sh`（BIN 默认即 `gRPCServerCLI.r21-1207-stable`）
  与 `run_grpc_server_r21_pass36.sh` 均启动本钉版；`run_grpc_server_r21_i8x_fp16.sh` 保留为回退。
- 画质：i8x/i4x 三分辨率人眼目视无纵向劣化、无接缝、无乱码；auto tile overlap=6 未变。
- 运行镜像不变：`dt-grpc-build-22.04:r21-1207-stable`（`de4bb7f3444c`，cudnn 9.8.0.87），二进制以挂载方式替换。

---

## 2026-12-08 pass42b 替换后的验收基线（i4x 双参考 refs-only，1024×1536 / 8 步 / cfg1.0，seed 42/44/46）

| 请求 | 耗时 | rc | 服务状态 | 目检 |
|---|---|---|---|---|
| c3 冷启动 | 124.63s | 0 | running | 合格（亚洲女性白衬衫窗边肖像，无锯齿/纵向劣化） |
| c4 暖请求（旧崩溃点） | 75.75s | 0 | running | 合格，身份一致 |
| c5 暖请求 | 74.95s | 0 | running | 合格，画质稳定 |

- i8x 同链路二次调用复测：c3/c4/c5 = 126.99/87.10/87.63s，全部 rc0、无 abort；c4 为历史二次 OOM 崩溃点，现已稳定。
- 复测驱动：`/home/tom/sm75-out/run_p42b_seq.sh <bin> <name>`（i4x，无 `--weights-cache`）与 `run_p42b_i8x.sh`（i8x）；关键 env：`DT_DIT_OFFLOAD_ALL=1 DT_DIT_LAYER_WINDOW=4 DT_RESET_GPU_BETWEEN_REQUESTS=1 DT_RELEASE_UNET_BEFORE_DECODE=1`，ccv 硬 guard `CCV_VRAM_HARD_MB=10200 CCV_VRAM_RESERVE_MB=1024`。
- 画质：c3/c4/c5 人工目检无纵向劣化、无锯齿、无边缘噪点分布；双参考换脸身份保持正常。
- 已知遗留：双参考 1024×1536/8 暖请求约 75s，距 25–30s 目标仍有差距（#43）；edit2509(17.6GB)/多参考大 KV 的分层驻留+双缓冲（#30/#36）与 KV int8/int4 融合反量化（#37）在 pass43b 推进；pass42c 朴素 `-w16` 跨请求暖缓存已证伪回退，安全暖驻留须走分层+双缓冲+每请求预算。

---

## 2026-12-09 pass51a 替换后的验收基线（SeedVR2 3B q8p / 1 步 / DDIM / seed 42 / `--no-seedvr2-downscale`）

| 请求（输入 → 输出） | 耗时 | 状态 | 输出尺寸 | 边缘能量（FIND_EDGES std） |
|---|---|---|---|---|
| 512×768 → 512×768 | 46.97s | 冷启动 | 512×768 | 31.98（纯双线性 2× 11.75） |
| 512×768 → 1024×1536 | 23.61s | 暖 | 1024×1536 | 31.18（双线性 11.75，2.65×） |
| 512×768 → 1536×2304 | 51.16s | 暖 | 1536×2304 | 35.61（双线性 9.62，3.7×） |
| 512×768 → 2048×3072 | 85.83s | 冷 | 2048×3072 | 29.58（双线性 7.99，3.7×） |

- 解码轨迹：`DECODE-TRACE tiles=15 size=32x32 overlap=6`（512×768）→ `tiles=247`（2048×3072，解码 27.79s）。
- 门控轨迹：`[SEEDVR2-PLAN] input=512x768 result=2048x3072 latent=256x384 imageScaleFactor=1`，`MEM-GATE tier=blockSwap wRuntime=9029MB`
  （q8p 按 ×1.8 高估，真实约 5016MB；pass51 报告 S1 已量化此偏差）。
- 非回归：qwen_image_2.1_turbo q6p，512×768 / 8 步 / cfg1.0 / seed 42，暖态 19.21s（`sampling: 9 steps in 9.07s`、`decode: 0.89s`）。
  冷启动首请求 70.84s 与 pass49 的 23.47s 基线不可直比（该基线是暖态；冷态含模型加载）。
- 已知遗留（本版未修，均为 pass42b 起既有问题）：zimage `--refs-only` shuffle 静默忽略（`z_dual` 与 `z_t2i` MAE 0.00）；
  flux1 dev q5p 彩色噪点；edit2509 q6p 17.58GB 超过 budget 10751MB；SeedVR2 首步仍受门控高估拖住（pass51 S1 待实施）。
