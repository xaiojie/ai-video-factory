# AI 视频生成平台（自建算力 + 统一 API）仓库规划方案

> **核心定位**：当前作为**调研与评测资产中枢**（沉淀模型清单、工作流模板、A100/5090D 压测数据、提示词预设），后续无缝演进为**私有化视频生成 API 网关**——让上层业务（短剧系统、电商带货工具、漫剧生产线、前端/小程序）只需调用一套标准 HTTP API，完全屏蔽底层 ComfyUI 节点复杂度与多卡异构差异。

---

## 一、总体架构设计（调研 → 生产无缝演进）

```mermaid
flowchart TB
    subgraph Clients["上层调用方（业务系统 / 自动化脚本 / Web 控制台）"]
        C1["业务后端 / 剪辑工具"]
        C2["批量脚本 / 调研压测 CLI"]
    end

    subgraph Gateway["统一 API 网关层 (FastAPI)"]
        API["REST API: POST /v1/videos/generations\nGET /v1/videos/tasks/{id} + Webhook"]
        VAL["参数校验 & 黄金规则引擎\n(17k+5帧 / 32倍像素 / 自动7.3s分段)"]
        COMP["工作流动态编译器\n(Preset + Template JSON → Prompt Graph)"]
    end

    subgraph Queue["异步调度与存储层"]
        Q["任务队列 & 状态机\n(Phase 1-2: SQLite / Phase 3: Redis)"]
        ST["素材与成品存储\n(本地 12TB 归档 / MinIO / 阿里云 OSS)"]
    end

    subgraph Providers["可插拔执行层 (BaseVideoProvider)"]
        W1["本地 Worker #1\nRTX 5090D 32GB (ComfyUI + FlashVSR)"]
        W2["本地/云端 Worker #N\n多卡 5090 / A100 / H100 弹性池"]
        EXT["外部商业 API 适配器 (预留)\nMiniMax / 可灵 / HappyWan / Seedance"]
    end

    C1 & C2 --> API --> VAL --> COMP --> Q
    Q --> W1 & W2 & EXT
    W1 & W2 & EXT --> ST
    ST --> API
```

---

## 二、仓库目录结构规划（建议仓名：`ai-video-factory`）

```text
ai-video-factory/
├── README.md                           # 架构说明、本地一键启动、API 示例
├── pyproject.toml                      # 统一 uv 依赖管理与代码规范
├── .env.example                        # Worker 地址、API Key、存储路径模板
│
├── docs/                               # 【调研资产沉淀区】全部实测文档纳入版本管理
│   ├── architecture.md                 # 系统架构与演进设计
│   ├── api_spec.md                     # 对外 REST API 契约规范
│   ├── model_matrix.md                 # 不同显卡最优权重矩阵 (5090D NVFP4/FP8 vs A100 INT8)
│   ├── benchmarks/                     # 硬件压测报告归档
│   │   ├── 2026-12-22_a100_80g.md      # 今天产出的 A100 性能实测报告
│   │   └── 2026-12-22_5090d_32g.md     # 5090D 满配首测对比报告
│   └── pricing/
│       └── 2026-12_china_api_vs_selfhost.md  # 国产官方 API 价格与自建 TCO 对比
│
├── configs/                            # 【配置与清单】零硬编码
│   ├── model_manifest.yaml             # 全部 31 个权重的 ModelScope 源、目标路径、SHA256
│   ├── workers.yaml                    # GPU 节点注册表（显存档位、支持模态、并发数）
│   └── presets/                        # 场景化业务预设（直接给 API 的 preset 参数调用）
│       ├── ecommerce_ref2va_9x16.yaml  # 电商三图带货（自动走 7.3s 黄金窗 + FaceRefine + 1080P）
│       ├── drama_continuous_16x9.yaml  # 连续短剧（Ref2VA 锁角 + 6幕/导演台 + FlashVSR 1080P）
│       ├── guoman_anime_9x16.yaml      # 漫剧配音预设
│       └── effects_tvc.yaml            # 官方特效 Embeddings + Pika Flex 预设
│
├── workflows/                          # 【版本化 ComfyUI 模板库】与业务代码彻底解耦
│   ├── minimax_h3/
│   │   ├── t2va_selflift.json          # 纯文生音画
│   │   ├── i2va_fl2va.json             # 单图/首尾帧驱动
│   │   ├── ref2va_multi.json           # 多图主体锁定
│   │   ├── director_continuous.json    # 小黄瓜导演台 7.3s 潜空间无缝续写（主力模板）
│   │   └── controlnet_union2.json      # Fun ControlNet 2.0 精准控制
│   └── postprocess/
│       └── flashvsr_1080p.json         # FlashVSR-v1.1 1080P 超分模板（自适应 tile=512/256）
│
├── src/video_factory/                  # 【核心引擎代码】
│   ├── api/                            # FastAPI 统一 HTTP 网关
│   │   ├── app.py                      # 入口与路由注册
│   │   ├── routes_videos.py            # 提交任务、查状态、取消任务、下载/回调
│   │   ├── schemas.py                  # Pydantic 强类型入参/出参定义
│   │   └── auth.py                     # API Key 鉴权 + 调用日志/耗时成本统计
│   ├── core/
│   │   ├── compiler.py                 # 业务参数 + YAML Preset + Workflow JSON → 可执行图
│   │   ├── director_planner.py         # 长视频自动拆段（7.3s 黄金短窗 + 39帧重叠计算器）
│   │   ├── postprocess.py              # FFmpeg 1080P 裁剪封装、48kHz 音频 loudnorm、ffprobe 质检
│   │   └── router.py                   # 按任务类型/GPU 空闲度自动路由到最优 Worker
│   ├── providers/                      # 【执行后端抽象层】未来无缝扩卡或接外部 API
│   │   ├── base.py                     # 统一接口：submit() / poll() / cancel() / health()
│   │   ├── comfyui_worker.py           # ComfyUI HTTP/WS 执行器（含自动 /free 显存保护与 OOM 回退）
│   │   └── external/                   # 预留：minimax_api.py / kling_api.py / happywan_api.py
│   ├── queue/
│   │   ├── store.py                    # 任务持久化（Phase 1-2 SQLite，Phase 3 切 PostgreSQL/Redis）
│   │   └── runner.py                   # 异步消费调度器 + Webhook 重试推送
│   └── storage/
│       ├── local.py                    # 本地 12TB 机械盘按日期/业务归档
│       └── oss.py                      # 预留阿里云 OSS / S3 / MinIO 签名 URL
│
├── ops/                                # 【装机与模型同步工具】
│   ├── download_models.py              # 按 model_manifest.yaml 16线程极速拉齐任意新机权重
│   ├── worker_healthcheck.py           # 显卡温度/显存/ComfyUI 存活探针
│   └── deploy_5090d_win.md             # 5090D Windows 生产部署手册
│
├── experiments/                        # 【调研实验脚本】不污染主代码
│   ├── batch_runner.py                 # 批量跑场景测试（支持从 CSV/YAML 读分镜）
│   └── ab_benchmark.py                 # 同种子多模型/多步数 AB 对比自动出表
│
└── tests/                              # 单元测试（编译器、帧数对齐、API Mock 测试）
```

---

## 三、核心对外 API 契约设计（未来业务系统就这么调）

设计遵循极简异步任务规范（兼容主流视频生成 API 习惯），调用方**完全不需要知道 ComfyUI、节点 ID、帧数公式 `17k+5` 或 FlashVSR**：

### 1. 创建视频生成任务：`POST /v1/videos/generations`
```json
{
  "mode": "director_continuous",
  "preset": "ecommerce_ref2va_9x16",
  "aspect_ratio": "9:16",
  "duration_sec": 15,
  "resolution": "1080p",
  "quality": "high_8step",
  "prompt": "女博主在阳光大理石厨房拿起翡翠金咖啡机热情口播：“早八人的续命神器来了……”",
  "references": {
    "images": [
      {"role": "subject", "url": "https://.../creator.jpg"},
      {"role": "product", "url": "https://.../coffee_maker.jpg"},
      {"role": "scene", "url": "https://.../kitchen.jpg"}
    ]
  },
  "effects": {
    "embedding": null,
    "face_refine": true
  },
  "seed": 202601,
  "callback_url": "https://your-biz.com/webhooks/video-done"
}
```
> **底层自动完成的“隐形脏活”**：
> - 自动下载/缓存参考图到 Worker `input/` 目录；
> - `duration_sec > 10` 时自动启用**小黄瓜导演台 7.3s 黄金短窗分段续写**（把今天实测出的最优画质+30%提速固化进引擎）；
> - `resolution == "1080p"` 时自动释放主模型显存并串接 **FlashVSR-v1.1** 超采样至精准 `1080×1920` / `1920×1080`；
> - 自动执行 `ffmpeg` 响度统一（`-16 LUFS`）+ `faststart` + `ffprobe` 音画流完整性校验；
> - 若显存偶发 OOM，自动降级分块参数重试，不直接把报错抛给业务方。

### 2. 查询任务进度与结果：`GET /v1/videos/tasks/{task_id}`
```json
{
  "task_id": "vid_20261222_9f8a21",
  "status": "succeeded",
  "progress": 100,
  "worker_id": "win-5090d-01",
  "video_url": "https://cdn.example.com/outputs/vid_20261222_9f8a21.mp4",
  "meta": {
    "width": 1080,
    "height": 1920,
    "fps": 24,
    "duration_sec": 15.08,
    "has_audio": true,
    "size_mb": 14.2
  },
  "metrics": {
    "queue_wait_sec": 1.2,
    "h3_gen_sec": 128.4,
    "flashvsr_sec": 42.1,
    "total_sec": 175.0
  }
}
```

---

## 四、三阶段渐进式实施路线（不搞过度设计，每步立即可用）

| 阶段 | 时间目标 | 核心交付物 | 达成效果 |
| :--- | :--- | :--- | :--- |
| **Phase 1：调研资产仓库化** | 1~2 天（当前即可建） | 初始化 Git 仓、归档今天全部报告与工作流模板、整理 `model_manifest.yaml`、抽离干净的 `ComfyUIWorker` Python SDK | 告别散落临时脚本，任何新机器一条命令拉齐环境与权重，所有实验可复现 |
| **Phase 2：5090D 单机私有 API 上线** | 3~5 天 | 上线 `FastAPI` + SQLite 异步队列 + 6 套标准 Preset + 自动 FlashVSR 1080P + Webhook 回调 + Swagger 在线调试文档 | 你的业务系统/前端/脚本可直接发 HTTP 请求排队出片，7×24 无人值守跑满 5090D |
| **Phase 3：多卡集群 & 商业级运营** | 按放量节奏 | 切 Redis 队列支持多台 5090/H100 Worker 横向扩容、接入 OSS 对象存储、增加 API Key 多租户计费统计、可选接外部 API 溢流兜底 | 具备承接外部商单或独立 SaaS/内部中台的高并发生产能力 |

---

### 下一步建议
如果你认可这套规划，告诉我以下 3 点，我现在就可以直接在 `/Volumes/OS/Work/个人开发/` 下为你把 **Phase 1 仓库骨架** 初始化建好（并把今天的两份实测报告和核心工具先整理入库）：
1. **仓库名称**：默认用 `ai-video-factory` 还是你有偏好的名字？
2. **Phase 2 技术栈**：确认用 **`Python + FastAPI + uv + SQLite（后续无缝切 Redis）`** 是否符合你团队习惯？
3. **存储方式**：初期成品返回直接走 **本地 HTTP 静态文件/内网直链**，还是你已有 **阿里云 OSS / MinIO / 腾讯云 COS**？
