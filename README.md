# AI Video Factory

面向**自建 GPU 算力集群（RTX 5090D / A100 / H100）**的私有化 AI 视频生成平台与统一 API 网关，内置 **MiniMax H3 音画同步 + 小黄瓜导演台 7.3s 黄金短窗续写 + FlashVSR-v1.1 真 1080P 超分** 生产管线，并预留多卡池与外部商业 API 可插拔扩展接口。

## 核心特性
- **调研资产全沉淀**：`docs/` 归档了 A100 80G 性能实测、国产视频模型官方 API 定价与自建 TCO 对比、显卡权重选型矩阵。
- **零 ComfyUI 节点复杂度**：业务方只需调 `POST /v1/videos/generations`，底层自动完成：
  - MiniMax H3 帧数自动对齐（`17k + 5`）与 32 倍数分辨率校验；
  - 长视频自动走 **小黄瓜导演台 7.3s（175 帧 / 39 帧重叠）黄金短窗潜空间接力**（画质更锐、提速 ~30%）；
  - 请求 `1080p` 时自动释放显存并串接 **FlashVSR-v1.1** 2× 超采样至精准 `1920×1080` / `1080×1920`（显存 OOM 自动回退 `tile=256`）；
  - `ffmpeg` 48kHz 立体声 `-16 LUFS` 响度标准化 + `+faststart` 封装 + `ffprobe` 质检。
- **一键模型拉齐**：`ops/download_models.py` 支持按 `--profile 5090d` 或 `--profile a100` 从 ModelScope 16 线程高速拉齐权重。

## 快速启动

```bash
# 1. 安装依赖
uv sync --extra dev

# 2. 运行核心单元测试
uv run pytest

# 3. 复制环境变量并启动 API 服务
cp .env.example .env
uv run vf-server
# 打开 Swagger 文档: http://127.0.0.1:8090/docs
```

## 调用示例

```bash
curl -X POST http://127.0.0.1:8090/v1/videos/generations \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret-change-me" \
  -d '{
    "mode": "director_continuous",
    "preset": "ecommerce_ref2va_9x16",
    "aspect_ratio": "9:16",
    "duration_sec": 15,
    "resolution": "1080p",
    "prompt": "女主播在明亮直播间手持琥珀精华液自然微笑口播：“姐妹们看这个质地，一抹化水完全不黏腻！”"
  }'
```

## 目录导航
- `docs/`：架构规划、A100/5090D 性能实测、国产官方 API 价格调研
- `configs/`：ModelScope 模型清单 `model_manifest.yaml`、Worker 注册表、业务场景 Preset
- `src/video_factory/`：FastAPI 网关、工作流编译器、小黄瓜导演台时间线规划器、ComfyUI 执行器、FFmpeg 后处理、SQLite 任务队列
- `ops/`：16 线程高速权重拉取工具与运维脚本
- `tests/`：核心逻辑单元测试
