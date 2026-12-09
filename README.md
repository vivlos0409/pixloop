# pixloop (MVP v0.1)

本地 **ComfyUI 生图 + 云端 VLM 自动视觉质检重绘闭环** CLI 工具。

## 核心能力

- **零本地显存开销的视觉质检**：VLM 默认调用 OpenAI 兼容云端 API（支持 OpenAI / Gemini OpenAI 兼容端 / DeepSeek / 自建反代），图片发送前自动经 Pillow 等比压缩为 JPEG Base64。
- **动态工作流解析与补丁**：自动识别 ComfyUI API 格式工作流中的 `KSampler`（及上游 Positive / Negative 文本节点、Latent、SaveImage），也支持在 `config.yaml` 中显式指定 `node_map`。
- **受控调参状态机**：根据 VLM 返回的结构化缺陷与调参建议，自动调整 `Seed / CFG / Steps / Negative Prompt`，并严格执行单步步幅限制、全局边界裁剪、负面词去重与数量上限保护。
- **单文件 HTML 对比报告**：每次运行自动生成 `report.html`，展示每轮图像（点击放大）、参数变化、分项评分、缺陷清单、VLM 评语与下轮调参理由。

## 快速开始

### 1. 安装

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. 配置

1. 在 ComfyUI 中开启 Dev Mode，使用 **Save (API Format)** 导出工作流覆盖 `workflows/workflow_api.json`。
2. 设置 VLM API Key 环境变量并按需编辑 `config.yaml`：

```bash
export PIXLOOP_VLM_API_KEY="your-api-key"
```

### 3. 常用命令

```bash
# 在新目录初始化模板配置与占位工作流
pixloop init

# 检查工作流节点识别与初始参数是否正确
pixloop inspect-workflow workflows/workflow_api.json

# 测试 VLM 连通性与结构化 JSON 输出（可传本地图片）
pixloop test-vlm path/to/sample.png

# 运行完整生图 -> 质检 -> 调参重绘闭环
pixloop run --max-rounds 4 --pass-score 8.0

# 覆盖提示词与初始参数运行
pixloop run --prompt "1girl, silver hair, holding a fan" --cfg 5.0 --steps 30 --seed 12345
```

运行完成后，产物保存在 `outputs/<run_id>/`：
- `round_01.png`, `round_02.png`, ...
- `run_summary.json`
- `report.html`（直接用浏览器打开查看对比报告）

## 目录结构

```text
pixloop/
├── config.yaml               # ComfyUI 地址、VLM API 配置、调参边界、质检预设
├── workflows/
│   └── workflow_api.json     # ComfyUI API 格式工作流（占位）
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
