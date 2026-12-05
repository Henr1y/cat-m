# CAT-M v5

[English](README.md) · **简体中文**

**面向制造的计算机辅助公差研究平台**

CAT-M 接收同一零件版本的 **STEP AP242** 和 **QIF 3.0 MBD** 文件，生成可审计的加工工艺路线、预测三维表面和虚拟检测结果。你可以从一项设计要求追溯到对应的加工工序，修改工艺参数，再比较修订前后的预测结果。

[功能总览](#功能总览) · [快速上手](#快速上手) · [核心技术路线](#核心技术路线) · [验证与研究范围](#验证与研究范围)

> **研究工作台。** Rules 基准模式支持离线运行，无需 API 密钥。Windows 试点部署已完成 CTC‑01 流程验收。

## 功能总览

| 功能 | 可以做什么 |
| --- | --- |
| **成对 MBD 导入** | 上传同一零件版本的 STEP AP242 几何与 PMI 文件，以及含拓扑的 QIF 3.0 质量模型。查看输入校验与跨标准关联审计。 |
| **加工特征识别与追溯** | 结合 AAGNet、GRC-ID 实例解码和几何检查识别加工特征。通过证据图追溯几何面、PMI、QIF 特性、基准、装夹和工序。 |
| **可审计的工艺规划** | 生成并审计 CAPP 候选路线，检查工序顺序、基准驱动的装夹方案、机床、刀具、切削参数窗口和约束。支持离线 Rules 模式与可选的 LLM 辅助模式。 |
| **交互式工艺修订** | 调整工序顺序、加工方法、资源或切削参数。重新计算预测表面和虚拟计量，并将修订关联到原算例。 |
| **三维检查与虚拟计量** | 查看皮肤模型形状（SMS）、色谱偏差和模拟坐标测量。点选几何面或工序以高亮对应证据，查看特性结果、拟合可靠性和未评估项。 |
| **方案对比与导出** | 比较两个已完成的算例，包括原方案和修订方案。检查工艺路线与预测符合性差异，下载 JSON、CSV、GLB 等结果文件。 |
| **任务队列与基准算例** | 查看运行状态和取消任务，重跑 NIST 参考模型与合成参数化算例。配置独立实验结果后，可在科学验证页面查看。 |

## 快速上手

### 从源码本机运行

成对算例需要 Python 3.10、CAD 库与神经网络依赖。React 前端使用 Node.js 和 npm 构建。在 Windows 上，请先打开可以运行 Conda 的终端。

```powershell
git clone https://github.com/Henr1y/cat-m.git
cd cat-m
conda env create -f environment.yml
conda activate cat-m
python scripts/fetch_aagnet_raw.py
python scripts/doctor.py
cd frontend
npm ci
npm run build
cd ..
python app.py --host 127.0.0.1 --port 7862
```

在浏览器中打开 **`http://127.0.0.1:7862`**。安装阶段需要下载上游 AAGNet 资源，准备好后即可离线使用 Rules 基准模式。CAD 环境的细节见[部署说明](docs/deployment.md)。

### 运行 CTC‑01

1. 打开 **上传与算例 / Upload & Cases**，选择 **Deterministic Rule Baseline (No LLM)**。
2. 从参考算例启动新的 **CTC‑01**，也可以从 [data/samples](data/samples) 上传匹配的 STEP 与 QIF 文件。
3. 任务完成后，在 **Pipeline & Gates** 查看证据审计，在 **CAPP & HITL Editor** 查看加工工艺，在 **Skin Model Shape** 查看三维表面和虚拟计量。
4. 修改一项允许调整的切削参数并重新计算。在 **Plan Comparison** 中与原算例并排对比。

### 配置 LLM 模式（可选）

在服务器上把 [`.env.example`](.env.example) 复制为 `.env`，设置 `LLM_PROVIDER` 和获准使用的服务凭据。重启后，在页面选择 **Evidence-Constrained LLM + KG/RAG**。LLM 模式会把请求上下文发送给所选服务。需要将研究数据保留在本机时，请使用 Rules 模式。

### 部署为在线服务

构建并测试选定的源码版本，在持续运行的服务器上使用兼容的 CAD 环境启动。通过 HTTPS 网关提供浏览器访问，并按使用对象配置认证。本机示例仅监听回环地址。参见[架构](docs/architecture.md)和[部署说明](docs/deployment.md)。使用 Windows 试点部署包的运维人员也可参阅[操作指南](CAT-M-v5-Deployment.txt)，其中包括 Caddy 安装、证书、实验室登录和部署验证。

## 核心技术路线

```mermaid
flowchart TD
    STEP["STEP AP242 · 几何、PMI 与基准"]
    QIF["QIF 3.0 · 拓扑与质量特性"]
    FEATURES["AAGNet 与 GRC-ID 加工特征识别"]
    MATCH["审计 AP242 与 QIF 间的关联"]
    GRAPH["关联几何面、特征、PMI、质量特性与基准"]
    CAPP["生成并审计 CAPP 候选路线"]
    SMS["通过 SMS 预测表面偏差"]
    VM["模拟检测并评估公差"]
    REVIEW["审阅证据、编辑路线、比较算例"]

    STEP --> FEATURES --> GRAPH
    STEP --> MATCH
    QIF --> MATCH --> GRAPH
    GRAPH --> CAPP --> SMS --> VM --> REVIEW
    REVIEW -. "重新计算修订" .-> CAPP
```

- **证据融合。** AP242 提供设计几何、PMI 与基准引用。QIF 提供质量特征、质量特性与拓扑。跨标准几何关联保留原生标识和审计记录，无法明确对应的项保留为未决。
- **特征识别与工艺规划。** AAGNet 与 GRC-ID 提供特征证据，并接受几何与拓扑检查。工艺规划器结合证据和制造资源目录生成候选路线，分配装夹和加工资源并审计约束。LLM 模式可对检索到的上下文与结构化证据辅助推理。
- **预测与审阅。** 工艺路线驱动制造误差模型和物理尺度的 SMS。虚拟计量在预测表面上评估特性，21 阶段执行记录保留每步证据，修订算例可追溯到原算例。

| 层级 | 技术 |
| --- | --- |
| 浏览器工作台 | React、TypeScript、Vite、交互式 GLB 三维查看 |
| 服务与计算任务 | Python、FastAPI、Uvicorn、持久队列与隔离计算进程 |
| CAD 与特征识别 | Open CASCADE、pythonOCC、occwl、AAGNet、PyTorch、DGL |
| 数值计算与渲染 | NumPy、SciPy、VTK、Matplotlib |
| 试点 HTTPS 网关 | Caddy、TLS、实验室登录与回环后端 |

## 项目目录

| 路径 | 内容 |
| --- | --- |
| [frontend/](frontend) 和 [app.py](app.py) | React 工作台和 Python 服务入口 |
| [tolrag/](tolrag) 和 [New_AAGNET/](New_AAGNET) | 双源处理、工艺规划、虚拟计量和神经特征识别适配 |
| [data/samples/](data/samples) 和 [data/benchmark/](data/benchmark) | 上手模型、基准算例和来源记录 |
| [deployment/](deployment) 和 [scripts/](scripts) | 运行时安装、诊断与网关管理 |
| [tests/](tests) 和 [docs/](docs) | 输入与服务测试、架构与部署文档 |

运行后，算例保存到 `outputs/runs/`，常用产物包括 `run_manifest.json`、`unified_evidence_graph.json`、`capp_plan.json`、`skin_model_shape.glb` 和 `virtual_metrology.csv`。

## 验证与研究范围

Windows 试点已完成一次新的 **CTC‑01 Rules 算例**，检查了工艺路线、GLB 三维曲面、虚拟计量，以及工艺修订与原算例的对比。部署验证覆盖 HTTPS 与认证行为。**预测表面与虚拟计量属于研究估计，物理验证需要独立测量与适用的验收标准。**

NIST AP242 参考数据、QIF Community 样例、上游 AAGNet 和浏览器查看器分别保留其来源和许可条款。参见[第三方声明](docs/third_party.md)及 [data/samples](data/samples) 中的说明。
