# Incident Report — Windows Native Teardown & DLL Crashes (`2026-11-25`)

**Status:** Resolved (`exit code 0` on both `pytest` and figure generation).

---

## 1. Problem Observed
1. Running `pytest tests/ -v` passed every assertion (`93 passed`), then aborted during Windows interpreter shutdown with native C-runtime code `-1073740791` (`0xC0000409`).
2. Running standalone `scripts/generate_readme_figures.py` exited midway with Windows access violation `-1073741819` (`0xC0000005`) before writing `ground_truth_reconciliation.png`.

---

## 2. Root Cause
- **CUDA Booster Mismatch on Exit:** Serialized XGBoost pickles carried `device="cuda:0"`. `load_production_models()` patched estimators to CPU via `restore_estimator_boosters()`, while `load_verified_model()` returned raw CUDA-bound estimators to `app.py` and `src/ai/workflow.py`, conflicting with OpenMP/`onnxruntime` destructors on process exit.
- **Windows DLL Load Order:** `scripts/generate_readme_figures.py` imported `matplotlib`/`pandas` before `src` (`onnxruntime` preload in [`src/__init__.py`](../../src/__init__.py)), triggering an OpenMP/ONNX initialization collision.

---

## 3. Fix & Verification
- **Fixes Applied:** Moved `restore_estimator_boosters(model)` directly inside [`load_verified_model`](../../src/model_loader.py) so every caller receives a CPU estimator automatically, and added `import src` before `matplotlib`/`pandas` in [`scripts/generate_readme_figures.py`](../../scripts/generate_readme_figures.py).
- **Verified:** Re-ran `python -u scripts/generate_readme_figures.py` (`EXIT=0`, all 3 PNGs generated) and full `pytest tests/ -v` (`EXIT=0`).
- **Known limitation:** Windows-specific OpenMP `KMP_DUPLICATE_LIB_OK=TRUE` workaround remains needed in `src/__init__.py` when mixing XGBoost, LightGBM, SHAP, and ONNXRuntime in one Python process.
