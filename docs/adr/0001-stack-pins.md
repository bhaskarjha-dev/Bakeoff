# ADR-0001: Stack Pins and Runtime Compatibility

- **Status:** Accepted (`2026-11-28`)
- **Context:** Pin reproducible Python, CUDA, ML, evaluation, and QA dependencies verified for Windows `NVIDIA RTX 3500 Ada 12 GB` (CUDA 13.2 driver) and Linux CPU/T4 CI runners.
- **Decision:**
  - Python `>=3.14,<3.15` managed by `uv` (`uv.lock`), with Windows `torch 2.15.0+cu132` sourced from `https://download.pytorch.org/whl/cu132` and Linux runners resolving standard PyPI wheels.
  - Core ML pins: `transformers>=5.24.0`, `peft>=0.20.0`, `bitsandbytes>=0.50.2`, `trl>=1.18.0` (used strictly for step-loss parity verification against `src/bakeoff/train.py`), `xgboost>=3.4.0`, `shap>=0.54.0`, `mlflow>=3.18.0` (`sqlite:///mlflow.db`).
  - Evaluation & QA pins: `inspect-ai>=0.3.280`, `scipy>=1.18.0`, `statsmodels>=0.15.0`, `pydantic>=2.14.0`, `ruff>=0.17.0`, `pyrefly>=1.5.0`, `pytest>=9.2.0`, `hypothesis>=6.150.0`.
  - Direct official provider SDKs (`google-genai>=1.60.0`, `openai>=2.20.0`, `anthropic>=0.75.0`) with zero third-party proxy routers.
- **Revisit Trigger:** Re-verify pins and CVSS `7.0+` advisories prior to final benchmark lock.
