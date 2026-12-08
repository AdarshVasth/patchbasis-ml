# Validation — 8 December 2026

Performed locally using Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1, Pillow 13.0.0, Streamlit 1.68.0 and pytest 9.2.0. Complete environment is pinned in `requirements-tested.txt`.

- `python -m pytest -q`: **12 passed**.
- `python evaluate.py`: actual PCA fit on 2,048 clean training patches and comparisons on eight separate scenes, each with noisy/PCA/blur results; benchmark and sample array saved, local previews generated.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q denoise.py app.py evaluate.py tests`: passed.
- Streamlit loopback `/_stcore/health`: HTTP 200, body `ok`, port 8538; server terminated after the check.

Tests check exact patch layout and roundtrip, the full training array received by PCA, absence of refits during evaluation, basis orthogonality, full-rank noisy-input reconstruction, truncated reconstruction against scikit-learn transform/inverse_transform, seeded reproducibility, noise clipping, hand-computed metrics, per-scene aggregation, finite benchmark results, invalid inputs and nonmutation.

PNG encoding was verified by fully decoding the output with Pillow and comparing every pixel with the expected rounded uint8 array. Clean and PCA preview files were also inspected locally. This is not a manual audit of the browser interface.

AppTest executes the app, changes scene/component/noise controls and verifies changed metrics and expected table shape without app exceptions. No external-image quality validation, public deployment or natural-image performance claim is made. Gaussian blur outperformed PCA on the included fixed benchmark.
