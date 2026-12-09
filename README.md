# pixloop

> 本地 **ComfyUI 生图 + 云端 VLM 自动视觉质检重绘闭环** CLI 工具（MVP v0.1）

## 项目简介

在使用本地 ComfyUI 批量出图或调试工作流时，往往需要人工反复肉眼检查手部崩坏、解剖异常、伪影或提示词偏离，再手动修改 Seed、CFG、Steps 或 Negative Prompt 重新抽卡。

`pixloop` 将这一过程自动化：它通过本地 ComfyUI API 执行生图，将生成图压缩后发送至云端多模态视觉模型（VLM，兼容 OpenAI 接口，不占用本地显存）进行结构化视觉质检与打分；若未达标，则由受控调参引擎在安全边界内自动修正参数并触发下一轮重绘，直至达到质量阈值或触达最大轮次，最终生成一份可离线打开的 **HTML 对比报告**，完整记录每一轮的图像、参数变化、评分与缺陷诊断。

## 工作流闭环

```text
workflow_api.json
       │
       ▼
[Workflow Patcher] ── 注入 Seed / CFG / Steps / Positive & Negative Prompt
       │
       ▼
[ComfyUI Client]   ── HTTP 提交 + WebSocket 监听进度（支持 HTTP 轮询回退）
       │
       ▼
[VLM Inspector]    ── Pillow 等比压缩 → JPEG Base64 → 云端 VLM 结构化 JSON 质检
       │
       ├── 达标（分数 >= 阈值且无高严重度缺陷）──▶ 输出最佳图 + HTML 对比报告
       │
       └── 未达标 & 未超最大轮次 ──▶ [Parameter Tuner] 边界裁剪调参 ──▶ 下一轮重绘
```

## 核心特性

- **零本地显存占用的视觉质检**：VLM 默认通过 OpenAI 兼容 API 调用云端模型（可灵活切换 OpenAI、Gemini OpenAI 兼容端、DeepSeek 或自建反代），图片发送前自动等比缩放并压缩为 JPEG Base64。
- **动态工作流解析与补丁**：自动识别 ComfyUI API 格式工作流中的 `KSampler` / `KSamplerAdvanced` 及上游 Positive / Negative 文本节点、Latent 与 SaveImage 节点，也支持在 `config.yaml` 中通过 `node_map` 显式指定节点 ID。
- **安全边界保护的调参状态机**：结合 VLM 返回的结构化缺陷与调参建议，自动调整 `Seed / CFG / Steps / Negative Prompt`，并严格执行单步步幅上限、全局范围裁剪、负面词去重与累计数量上限，防止参数失控或原地死循环。
- **内置质检预设**：提供 `anime_character`（重点检查手部、解剖、五官、伪影与提示词一致）与 `general` 预设，可在 `config.yaml` 中自由扩展。
- **单文件离线 HTML 对比报告**：无外部 CDN 依赖，集中展示任务摘要、最佳轮次高亮、每轮图像（支持点击放大灯箱）、参数详情、分项评分条、缺陷严重度标签、VLM 评语及下轮调参决策。

## 快速开始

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

1. 在 ComfyUI 中开启 Dev Mode，使用 **Save (API Format)** 导出工作流覆盖 `workflows/workflow_api.json`。
2. 在环境变量中设置 VLM API Key，并按需修改 `config.yaml` 中的 `comfyui.base_url`、`vlm.base_url`、`vlm.model` 与调参边界：

```bash
export PIXLOOP_VLM_API_KEY="your-api-key"
```

### 3. 常用命令

```bash
# 在新目录生成模板 config.yaml 与占位 workflow_api.json
pixloop init

# 检查工作流节点识别结果与初始参数
pixloop inspect-workflow workflows/workflow_api.json

# 测试云端 VLM 连通性与结构化 JSON 质检输出
pixloop test-vlm path/to/sample.png

# 运行完整生图 -> 质检 -> 调参重绘闭环
pixloop run --max-rounds 4 --pass-score 8.0

# 命令行临时覆盖提示词与采样参数
pixloop run --prompt "1girl, silver hair, holding a fan" --cfg 5.0 --steps 30 --seed 12345
```

每次运行的产物保存在 `outputs/<run_id>/`：
- `round_01.png`, `round_02.png`, ...（各轮生成图）
- `run_summary.json`（完整结构化元数据）
- `report.html`（可视化对比报告）

## 目录结构

```text
pixloop/
├── config.yaml               # ComfyUI 地址、VLM API 配置、调参边界、质检预设
├── workflows/
│   └── workflow_api.json     # ComfyUI API 格式工作流（占位模板）
├── src/pixloop/
│   ├── cli.py                # CLI 入口（run / init / test-vlm / inspect-workflow）
│   ├── config.py             # 配置模型与 YAML / 环境变量加载
│   ├── models.py             # 核心数据模型
│   ├── comfy_client.py       # ComfyUI HTTP + WebSocket 客户端
│   ├── workflow_patcher.py   # 工作流节点自动追踪与参数补丁
│   ├── vlm_inspector.py      # 图片压缩、Base64 编码、VLM 结构化 JSON 质检
│   ├── controller.py         # 状态机与边界保护调参引擎
│   └── reporter.py           # 单文件 HTML 对比报告生成
├── tests/                    # 单元测试
├── pyproject.toml
└── README.md
```

## 运行测试

```bash
pytest -v
```
