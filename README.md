# pixloop

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

> 本地 **ComfyUI 生图 + 云端 VLM 自动视觉质检闭环** 双模态工具：同时支持 **ComfyUI 原生自定义节点** 与 **独立命令行 CLI**（v0.3.0）

## 项目简介

在使用本地 ComfyUI 批量出图或调试工作流时，往往需要人工反复肉眼排查手部崩坏、解剖异常、风格漂移、伪影或提示词偏离，再手动修改 Seed、CFG、Steps、LoRA 权重或 Negative Prompt 重新抽卡。

`pixloop` 将这一过程工程化、自动化，提供**双模态使用方式**：

1. **ComfyUI 原生自定义节点（v0.3.0 新增）**：直接克隆到 `ComfyUI/custom_nodes/` 即可在画布中拖出 4 个零本地显存占用的 VLM 视觉质检与门控节点，质检报告直接显示在节点卡片上，未达标自动阻断阶段二高清放大 / 保存。
2. **独立 CLI 批处理闭环**：通过本地 ComfyUI HTTP + WebSocket API 执行生图，将生成图压缩后发送至云端多模态视觉模型（VLM，OpenAI 兼容接口，不占用本地显存）进行结构化打分与缺陷诊断；支持**动态调参（Seed / CFG / Steps / LoRA 权重 / Negative Prompt）、两阶段高清放大、参考图一致性校验、实时落盘与断点续跑、批量抽卡 Top-K 自动精选**，并在结束后生成离线单文件 **HTML 对比报告**。

## 工作流闭环

```text
draft_workflow.json (+ 可选参考图)
         │
         ▼
[Workflow Patcher] ── 注入 Seed / CFG / Steps / LoRA 权重 / Positive & Negative Prompt
         │
         ▼
[ComfyUI Client]   ── HTTP 提交 + WebSocket 监听进度（支持 HTTP 轮询回退）
         │
         ▼
[VLM Inspector]    ── Pillow 等比压缩 → 云端 VLM 结构化质检（含参考图一致性打分）
         │
         ├── 未达标 & 未超最大轮次 ──▶ [Parameter Tuner] 边界裁剪调参 ──▶ 落盘并重绘
         │
         └── 达标 ──▶（可选）上传达标图至 ComfyUI → [Stage 2: upscale_workflow.json] 高清放大/细节修复
                                                                  │
                                                                  ▼
                                                        HTML 对比报告 + 最佳产物
```

## 核心特性

- **零本地显存占用的视觉质检**：VLM 默认调用 OpenAI 兼容云端 API（支持 OpenAI / Gemini OpenAI 兼容端 / Claude 网关 / DeepSeek / 自建反代），图片发送前自动等比缩放为 JPEG Base64，内置 **429/5xx 指数退避重试、坏 JSON 自动修正重试、Token 用量统计** 与 `response_format` 降级。
- **两阶段高清放大路由**：阶段一使用 `draft_workflow.json` 低清快速抽卡质检，达标后自动通过 `/upload/image` 上传至 ComfyUI 并触发阶段二 `upscale_workflow.json` 高清放大与细节修复（可选终检）。
- **参考图一致性校验**：传入 `--reference <path>` 时，将参考图与生成图一并交由 VLM 对比人物/画风/服饰一致性，输出 `reference_similarity` 分数并纳入达标门控。
- **动态工作流解析与多架构兼容**：自动识别传统 `KSampler` / `KSamplerAdvanced`、**Flux / SD3.5 分离式节点（`SamplerCustomAdvanced` + `RandomNoise` + `FluxGuidance` + `BasicScheduler`）**、上游链接 Seed 节点、Positive/Negative 文本节点、`LoraLoader`、`EmptyLatentImage`、`LoadImage` 与 `SaveImage`，亦支持在 `config.yaml` 中显式覆盖 `node_map`。
- **安全边界保护的调参引擎**：对 `CFG / Steps / LoRA 权重` 严格执行单步步幅上限与全局 `[min, max]` 裁剪，对负面词去重并设累计数量上限。
- **实时落盘与断点续跑**：每轮结束后立即持久化 `run_summary.json`（含下一轮参数、已用种子与状态），异常中断后可通过 `pixloop resume <run_dir>` 无缝续跑。
- **批量抽卡与 Top-K 自动精选**：`pixloop batch` 连续抽取 N 张不同 Seed 候选图，由 VLM 统一打分排序，自动将 Top-K 复制归档至 `top_k/`（可选对 Top-K 自动执行阶段二放大）并生成批量对比 HTML 报告。
- **Rich 终端展示与自包含 HTML 报告**：终端实时展示进度条与结果表格；HTML 报告无外部 CDN 依赖，离线可开。

## 模式一：ComfyUI 自定义节点（推荐日常画布使用）

### 1. 安装到 ComfyUI

将本仓库直接克隆到 ComfyUI 的 `custom_nodes` 目录（无需覆盖 ComfyUI 自带的 PyTorch/CUDA 环境）：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/vivlos0409/pixloop.git ComfyUI-Pixloop
# 使用 ComfyUI 对应的 Python 环境安装轻量依赖（httpx / pydantic / Pillow / PyYAML）
pip install -r ComfyUI-Pixloop/requirements.txt
```

在启动 ComfyUI 前配置云端 VLM API Key 环境变量（或在 `Pixloop VLM Config` 节点的 `api_key_override` 中填入）：

```bash
export PIXLOOP_VLM_API_KEY="your-api-key"
```

重启 ComfyUI 后，在右键菜单 **`Pixloop`** 分类下即可找到全部 4 个节点。

### 2. 节点一览（4 个节点，零本地显存）

| 节点名称 | 用途 | 核心输出 |
| --- | --- | --- |
| **Pixloop VLM Config** | 配置云端 OpenAI 兼容 VLM 端点、模型名、API Key 环境变量、质检预设（`anime_character` / `general`）与及格阈值 | `vlm_config` |
| **Pixloop VLM Inspector** | 将 `IMAGE` Tensor 内存直转 PIL JPEG 发往云端 VLM 质检（支持接入 `reference_image` 测一致性），并**直接在节点卡片内展示中文评分/缺陷/调参报告** | `image`, `passed`, `score`, `ref_similarity`, `report_text`, `suggested_negative`, `cfg_delta`, `steps_delta`, `lora_delta` |
| **Pixloop Pass Gate** | 质检通配门控节点（`*` 端口，支持接入 `IMAGE` 或 `LATENT`）：通过时原样放行；未通过时触发 ComfyUI 原生 `ExecutionBlocker`，**自动跳过下游阶段二高清放大与保存，避免算力浪费** | `data` |
| **Pixloop Prompt Merger** | 将 VLM 输出的 `suggested_negative` 去重合并到基础提示词并限制最大追加条数，可直接接回 `CLIPTextEncode` | `merged_prompt` |

### 3. 两阶段生图推荐连线（草图质检 → 达标才放大）

```text
[Stage 1 草图生成 VAEDecode] ──▶ [Pixloop VLM Inspector] ──(image + passed)──▶ [Pixloop Pass Gate]
                                      ▲        │                                         │
                        [Pixloop VLM Config]   │ (节点卡片直接显示中文报告)                  ├── 未达标: ExecutionBlocker 阻断
                        (可选: LoadImage 参考图)  │                                         ▼
                                               └─ suggested_negative ──▶ [Pixloop Prompt Merger]   [Stage 2 高清放大 / SaveImage]
```

> 调试工作流时若想临时跳过云端 VLM 请求，将 `Pixloop VLM Inspector` 的 `enabled` 设为 `False` 即可一键直通放行。

---

## 模式二：独立 CLI 批处理闭环（快速开始）

### 1. 环境要求与安装

- Python 3.10+
- 本地已运行 ComfyUI（默认 `http://127.0.0.1:8188`）

```bash
git clone https://github.com/vivlos0409/pixloop.git
cd pixloop

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. 配置工作流与 VLM

1. 在 ComfyUI 中开启 Dev Mode，使用 **Save (API Format)** 导出工作流：
   - 阶段一低清抽卡工作流覆盖 `workflows/draft_workflow.json`
   - （可选）阶段二高清放大工作流覆盖 `workflows/upscale_workflow.json`
2. 配置环境变量并按需编辑 `config.yaml`：

```bash
export PIXLOOP_VLM_API_KEY="your-api-key"
```

### 3. 常用命令

```bash
# 0) 在新目录一键初始化 config.yaml 与阶段一/阶段二占位工作流
pixloop init

# 1) 检查工作流节点自动识别与初始参数（兼容 SD/SDXL/Anima/Flux）
pixloop inspect-workflow workflows/draft_workflow.json

# 2) 测试云端 VLM 连通性与结构化输出（支持 --reference 测一致性对比）
pixloop test-vlm path/to/sample.png --reference path/to/ref.png

# 3) 运行单任务自动质检重绘闭环（可启用两阶段放大与参考图校验）
pixloop run --max-rounds 4 --pass-score 8.0 --upscale --reference path/to/ref.png

# 4) 异常中断后断点续跑
pixloop resume outputs/run_20261209_230000

# 5) 批量抽卡 8 张并自动精选 Top-2（可选对 Top-2 执行高清放大）
pixloop batch --count 8 --top-k 2 --upscale-top-k
```

## 目录结构

```text
pixloop/
├── __init__.py                   # ComfyUI 自定义节点入口（NODE_CLASS_MAPPINGS / WEB_DIRECTORY）
├── requirements.txt              # ComfyUI 节点模式轻量依赖（不含 torch/numpy）
├── comfy_nodes/
│   ├── __init__.py               # 节点包导出
│   └── nodes.py                  # 4 个 ComfyUI 节点实现与 Tensor→PIL 内存直转
├── web/
│   └── pixloop_ui.js             # ComfyUI 前端扩展：节点卡片内嵌中文质检报告
├── config.yaml                   # ComfyUI 地址、VLM API 配置、参数安全边界、质检预设
├── workflows/
│   ├── draft_workflow.json       # 阶段一：低清快速抽卡工作流（API Format，含 LoRA）
│   └── upscale_workflow.json     # 阶段二：达标后的高清放大/细节修复工作流（API Format）
├── src/pixloop/
│   ├── cli.py                    # CLI 入口（run / batch / resume / init / test-vlm / inspect-workflow）
│   ├── config.py                 # 配置模型与 YAML / 环境变量加载
│   ├── models.py                 # 核心数据模型（单任务 / 断点状态 / 批量 Top-K）
│   ├── comfy_client.py           # ComfyUI HTTP + WebSocket 客户端（含上传与下载）
│   ├── workflow_patcher.py       # 工作流节点自动解析与补丁（含 LoRA 权重与 LoadImage）
│   ├── vlm_inspector.py          # 图片内存/磁盘压缩、参考图对比、429/5xx 重试、JSON 容错解析
│   ├── controller.py             # 核心状态机、调参引擎、两阶段路由与断点续跑
│   ├── batch_runner.py           # 批量抽卡与 Top-K 自动精选引擎
│   └── reporter.py               # 单任务与批量自包含 HTML 对比报告生成
├── tests/                        # CLI 与 ComfyUI 节点单元测试
├── pyproject.toml
└── README.md
```

## 运行测试

```bash
pytest -v
```
