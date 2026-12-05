# Deployment

Use a CAD-enabled Python 3.10 interpreter. On Windows, the launcher checks CAT_M_PYTHON, the project virtual environment, then the active Conda environment. Each web worker detects its inference device using its interpreter. GRC-ID training requires CUDA.

For a new workstation, create a Python 3.10 environment with compatible
`pythonocc-core`, `occt`, CPU DGL and occwl first. Install the editable project and
neural extras afterwards. PyTorch 2.3.1 and torchvision 0.18.1 are kept compatible;
do not let an unconstrained torchvision install silently replace PyTorch.

Obtain occwl from its upstream `AutodeskAILab/occwl` repository if not present.
Record its revision, OCCT version and DGL version alongside the experiment.
Fetch AAGNet using `scripts/fetch_aagnet_raw.py`; the downloaded MIT license and
revision manifest remain under `external/`. The project adapter loads the released
weights strictly with `weights_only=True`.

Configure `.env` using `.env.example`. API credentials are server-only.
The current provider is the official DeepSeek API (`LLM_PROVIDER=deepseek`,
`DEEPSEEK_MODEL=deepseek-flash`, serving V4.1 Flash). Supply `DEEPSEEK_API_KEY`
locally; keys are never bundled. The original Ark adapter remains selectable
with `LLM_PROVIDER=ark_deepseek` and a separate authorized Ark key.

Run `scripts/doctor.py`, then `python app.py --host 127.0.0.1 --port 7862`.
Use `--host 0.0.0.0` only inside a controlled laboratory network with an appropriate
network access policy. The current service has shared history and no user accounts.

VTK rendering imports the minimal rendering modules, and writes captured images
through Pillow to avoid optional Windows Infovis/image DLL dependencies.
The 3D viewer is vendored; the frontend does not require an external CDN.

The existing OCCT 7.5.1/libtiff 4.4 environment expects `libdeflate.dll`; newer
libdeflate packages use a different filename. A checksum-verified conda-forge 1.14
compatibility DLL is retained under `external/native`, without replacing shared
environment files. Recreate it with `python scripts/setup_native.py` if needed.
New environments pin the compatible dependency in `environment.yml`.
