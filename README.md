# CAT-M v5

**English** · [简体中文](README.zh-CN.md)

**Computer-Aided Tolerancing for Manufacturing**

CAT-M is a self-hosted research workbench that turns a matched pair of **STEP AP242** and **QIF 3.0 MBD** models into an auditable machining process plan, a predicted 3D surface, and virtual inspection results. Use it to trace a design requirement to the operation that addresses it, then revise the route and compare the predicted outcome with the original.

[Features](#features) · [Quick start](#quick-start) · [Technical workflow](#technical-workflow) · [Verification](#verification-and-research-scope)

> **Research workbench.** The offline Rules baseline needs no API key. The Windows deployment and CTC-01 workflow have been exercised on a reference installation.

## Features

| Area | What you can do |
| --- | --- |
| **Paired MBD intake** | Upload STEP AP242 geometry and product and manufacturing information (PMI), plus a topology-bearing QIF 3.0 file for the same part revision. Inspect input validation and cross-standard association audits. |
| **Feature recognition and traceability** | Use AAGNet with GRC-ID instance decoding and geometric checks to identify machining features. Trace faces, PMI, QIF characteristics, datum frames, setups, and operations through the evidence graph. |
| **Audited process planning** | Generate and audit computer-aided process planning (CAPP) candidates. Inspect operation order, datum-driven setups, machine and tool choices, cutting windows, and constraint findings. Choose the offline Rules baseline or configure LLM-assisted planning. |
| **Interactive route revision** | Reorder operations or adjust processes, resources, and cutting parameters. Recompute the predicted surface and virtual metrology in a new run linked to the original. |
| **3D inspection and virtual metrology** | Inspect Skin Model Shapes (SMS), color-mapped deviations, and simulated coordinate measurements. Pick a face or an operation to highlight its linked evidence. Review characteristic-level results, fit reliability, and unassessed cases. |
| **Comparison and exports** | Compare two completed studies, including an original and its revision. Inspect route and conformance differences and download artifacts such as JSON, CSV, and GLB. |
| **Runs and benchmarks** | Track and cancel jobs in a persistent queue. Rerun bundled NIST reference pairs and synthetic parametric cases. The Scientific Validation view displays separate experiment artifacts when installed. |

## Quick start

### Run locally from source

The paired workflow uses Python 3.10 with the CAD and neural dependencies, plus Node.js and npm to build the React frontend. On Windows, start in a terminal with Conda available.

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

Open **`http://127.0.0.1:7862`**. The AAGNet setup fetches the upstream model assets once. The Rules baseline can run offline after setup. See [deployment notes](docs/deployment.md) for CAD environment details.

### Run CTC-01

1. In **Upload & Cases**, select **Deterministic Rule Baseline (No LLM)**.
2. Start a new **CTC-01** run or upload the matching STEP and QIF files from [data/samples](data/samples).
3. When the job completes, open **Pipeline & Gates** for the evidence audits, **CAPP & HITL Editor** for the machining route, and **Skin Model Shape** for the 3D surface and virtual metrology.
4. Edit an allowed cutting parameter, recompute, and open **Plan Comparison** to compare the new revision with its parent.

### Configure LLM mode (optional)

Copy [`.env.example`](.env.example) to `.env` on the server. Set `LLM_PROVIDER` and the credentials for an approved provider, restart CAT-M, and select **Evidence-Constrained LLM + KG/RAG**. The provider receives the request context for LLM runs. Use Rules when the study must stay local.

### Deploy the web service

Build and test a chosen source revision, then run it with a compatible CAD environment on a persistent server. Publish the browser application through an HTTPS gateway with authentication appropriate to the audience. The application binds to loopback in the local example. See [architecture](docs/architecture.md) and [deployment](docs/deployment.md). For operators with the Windows pilot bundle, the [operator guide](CAT-M-v5-Deployment.txt) covers its packaged Caddy installer, certificate enrollment, shared lab login, and deployment verifier.

## Technical workflow

```mermaid
flowchart TD
    STEP["STEP AP242 · geometry, PMI, datums"]
    QIF["QIF 3.0 · topology and quality characteristics"]
    FEATURES["AAGNet and GRC-ID feature recognition"]
    MATCH["Audit associations across AP242 and QIF"]
    GRAPH["Link faces, features, PMI, characteristics, and datums"]
    CAPP["Generate and audit CAPP candidates"]
    SMS["Predict surface deviations with Skin Model Shapes"]
    VM["Simulate inspection and evaluate tolerances"]
    REVIEW["Review evidence, edit the route, and compare runs"]

    STEP --> FEATURES --> GRAPH
    STEP --> MATCH
    QIF --> MATCH --> GRAPH
    GRAPH --> CAPP --> SMS --> VM --> REVIEW
    REVIEW -. "Recompute a revision" .-> CAPP
```

- **Evidence fusion.** AP242 supplies the design geometry, PMI, and datum references. QIF contributes quality features, characteristics, and topology. Geometric matching records the association and its audit separately from native identifiers. Ambiguous matches remain unresolved.
- **Feature recognition and planning.** AAGNet and GRC-ID produce feature evidence, which is checked against geometry and topology. The planner uses the linked evidence and manufacturing catalogs to build candidate routes, assign setups and resources, and audit constraints. LLM mode adds reasoning over retrieved context and the structured planning evidence.
- **Prediction and review.** The selected route drives the manufacturing-error model and physical-scale SMS. The virtual metrology stage evaluates characteristics on the predicted geometry. The 21-stage trace and per-run artifacts carry the evidence into the UI. Revisions retain a link to their parent run.

| Layer | Implementation |
| --- | --- |
| Browser workspace | React, TypeScript, Vite, interactive GLB/3D evidence views |
| Service and jobs | Python, FastAPI, Uvicorn, persistent queue with a process-isolated worker |
| Geometry and feature recognition | Open CASCADE via pythonOCC and occwl, AAGNet, PyTorch, DGL |
| Numerical modeling and rendering | NumPy, SciPy, VTK, Matplotlib |
| Private HTTPS | Caddy gateway, internal TLS certificate, shared lab login, loopback backend |

## Repository layout

Use the source tree below to browse or clone the project. The CAD dependencies and model assets are provisioned during setup.

| Path | Purpose |
| --- | --- |
| `frontend/` and `app.py` | React workspace and Python launcher |
| `tolrag/` and `New_AAGNET/` | Paired processing, planning, metrology, and feature-recognition adapter |
| `data/samples/` and `data/benchmark/` | First-run inputs, benchmark cases, and provenance |
| `deployment/` and `scripts/` | Runtime installation, diagnostics, and lab gateway management |
| `CAT-M-v5-Deployment.txt` and `docs/` | Operator guide, architecture, deployment notes, and third-party notices |
| `outputs/runs/` | Generated studies, stage logs, and result artifacts after a run |

Useful result files include `run_manifest.json`, `unified_evidence_graph.json`, `capp_plan.json`, `skin_model_shape.glb`, and `virtual_metrology.csv`.

## Verification and research scope

The Windows pilot was exercised with a fresh **CTC-01 Rules run**, including the CAPP route, GLB surface, virtual metrology, and a revised route compared against its parent. The bundled verifier checks deployment behavior and HTTPS authentication. **Predictive surfaces and virtual measurements are research estimates. Physical validation requires independent measurements and fit-for-purpose acceptance criteria.** Historical research runs and experiment tables are maintained separately.

NIST AP242 reference inputs, QIF Community samples, the upstream AAGNet dependency, and the vendored browser viewer carry their respective provenance and terms. See [third-party notices](docs/third_party.md) and the notices under [data/samples](data/samples).
