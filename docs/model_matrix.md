# 主流候选显卡与 MiniMax H3 最优权重选型矩阵

仓库通过 `VF_HARDWARE_PROFILE` 与业务代码完全解耦，未来无论最终选定哪款显卡，只需切换对应 Profile 即可自动命中该架构的原生硬件算子。

| Profile 标识 | 代表显卡 | 架构 / 显存 | 原生硬件量化 | 推荐主模型（DiT） | 推荐文本编码器 | 定位与特点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `4090` | RTX 4090 / 4090D | Ada (`sm_89`) / 24~48GB | **FP8** | `pruned_fp8_scaled` (19.5G) | `int8_convrot` (25.3G) | 单卡月租门槛最低，需 64G+ 内存做换入 |
| `5090` / `5090d` | RTX 5090 / 5090D | Blackwell (`sm_120`) / 32GB | **FP8 + NVFP4** | `pruned_fp8_scaled` / `pruned_int8_convrot` (19.5G) | `int8_convrot` (25.3G, 中文口播优先) / `nvfp4_awq` (14.6G) | 性价比产能王牌，需 64~192G 内存缓存；部署必检 `sm_120` 时序稳定性 |
| `a100` | A100 SXM4 / PCIe | Ampere (`sm_80`) / 80GB | **INT8 + BF16** *(无FP8)* | `hybrid_int8` (19.5G) / `full_int8` (31.7G 旗舰仅慢 6%) | `int8_convrot` (25.3G) | 80G 显存全常驻，**避坑 FP8/NVFP4**，`tile=512` 稳定提速 19.2% |
| `h100` | H100 / H800 / H200 | Hopper (`sm_90`) / 80~141GB | **FP8 + BF16** | `pruned_fp8_scaled` / `full_bf16` | `int8_convrot` / `bf16` | 云机房企业级高吞吐主力，速度约 A100 的 2× |
| `pro6000` | RTX PRO 6000 Blackwell | Blackwell (`sm_120`) / 96GB | **FP8 + NVFP4 + BF16** | `full_int8` / `pruned_bf16` / `fp8` | `nvfp4_awq` / `int8_convrot` | 96G 全常驻 + 最新 Blackwell 算子，无短板终极卡 |

> **统一原则**：所有显卡均优先配 **`Video VAE FP16 (4.85G)`** + **`Audio VAE FP32 (0.56G)`** + **`小黄瓜导演台 7.3s 短窗续写`** + **`FlashVSR-v1.1 1080P`**。
