# PatchBasis ML

A small **learned image-reconstruction lab**: fit a PCA basis to clean 8×8 grayscale patches, project noisy test patches into a reduced subspace, and compare reconstruction with the noisy input and a Gaussian-blur baseline. Explore the results in a local Streamlit interface and download a reconstructed PNG.

This is classical unsupervised ML, not a generative image model, super-resolution system or photo-restoration product. The basis is learned from original synthetic scenes, not hard-coded smoothing weights.

## Run locally

Python 3.12 recommended; verified on 3.12.16. No API key, GPU, paid service, account, model download or external dataset is required. Installation needs internet; subsequent fitting and inference run locally on CPU.

```bash
git clone https://github.com/AdarshVasth/patchbasis-ml.git
cd patchbasis-ml
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Select a held-out scene, retained component count and noise level. Compare all four panels and the per-image metrics. Download the reconstruction or expand the fixed benchmark and variance plot. Stop with Ctrl+C.

`requirements-tested.txt` pins the actual tested environment; `requirements.txt` declares broader version ranges. Training occurs in memory and is cached. There is no serialized model loading, uploaded-photo workflow or external inference endpoint.

```bash
python -m pytest -q
python evaluate.py
python -m pip check
```

The evaluator regenerates four named text artifacts under `data/` and four PNG previews under the ignored `data/previews/` directory, overwriting these outputs. Previews are reproducible local outputs, not versioned repository inputs.

## What the model learns

1. Generate 32 clean scenes using seeds 0–31, each 64×64 pixels.
2. Divide each into 64 nonoverlapping 8×8 patches, flattening each patch into 64 features: **2,048 training patches** total.
3. Fit scikit-learn PCA with 64 components, full SVD and no whitening. The model learns the patch mean and ordered orthonormal directions.
4. At reconstruction time, subtract the learned mean, project each noisy patch onto the first k directions, project back, add the mean, assemble the blocks and clip to [0,1]. No clean test reference is supplied to reconstruction.
5. Compare against a fixed nonlearned Gaussian blur (sigma 0.7 pixels, reflected boundaries) applied to the same noisy image.

For a flattened patch x, learned mean m and first-k basis rows B:

```text
reconstruction = (x - m) @ B.T @ B + m
```

The interface offers k=4,12,24,64. These choices were fixed before evaluation; 12 is the default, not a selected optimum. All 64 directions reconstruct the noisy input and provide no denoising. Fewer directions can suppress noise while also losing real detail. The displayed cumulative explained variance describes **clean training variance**, not denoising accuracy.

## Measured benchmark

Actual fitting and reconstruction on 8 December 2026, scikit-learn 1.9.1. Test scenes use seeds 1000–1007, separate from training; noise RNG uses scene seed+50000. Fixed benchmark: k=12 and additive Gaussian noise standard deviation 0.12, clipped to [0,1]. No test images enter PCA fitting.

| Method | Mean MSE | Mean PSNR (dB) |
|---|---:|---:|
| Noisy input | 0.013336 | 18.7508 |
| Learned PCA reconstruction | 0.004788 | 23.2844 |
| Gaussian blur | **0.003502** | **24.5948** |

**The simple blur baseline performs better here.** PCA improves over the noisy input but does not establish superiority over conventional filtering. Do not claim otherwise from the learned variance plot or a visually pleasing example.

MSE averages squared pixel errors against the clean reference. PSNR is `-10*log10(MSE)` for data range 1, with an MSE floor of 1e-12 to cap exact-match PSNR at 120 dB. The table averages each scene's PSNR; it is not PSNR computed from the average MSE. Metrics use floating-point arrays before 8-bit PNG quantization. Higher PSNR is lower squared error here, not proof of perceptual quality or recovered factual detail.

This is eight descriptive test cases, not a statistical significance or natural-image quality claim. Changing settings after examining the test table calls for fresh final scenes. The fixed benchmark shown in the interface always uses 12 components and sigma 0.12, independently of the interactive controls above it.

## Architecture

| File | Responsibility |
|---|---|
| `denoise.py` | Original scene/noise generation, patch layout, actual PCA fitting, reconstruction, metrics and PNG encoding |
| `app.py` | Controls, four image panels, metrics, variance plot and downloads |
| `evaluate.py` | Fixed held-out benchmark and reproducible artifacts |
| `tests/` | Patch coordinates, fit boundaries, linear algebra properties, metrics, full PNG decode and UI interaction |
| `data/` | One complete clean sample array and benchmark results |
| `docs/LEARNING_GUIDE.md` | Short learning steps and internship discussion |
| `docs/VALIDATION.md` | Exact checks performed |

## Original data and rights

All scenes are generated by this repository and distributed under its MIT license. There are no external photographs, copied characters, personal images or third-party datasets. Each scene starts with a horizontal/vertical gradient plus a phase-shifted sinusoidal band, then overwrites four randomly positioned rectangles and two circles with sampled grayscale values. `scene(seed)` contains the complete deterministic construction. Noise is independently sampled, added in float space and clipped.

The sample CSV is a 64-row × 64-column matrix without a header; load it with `numpy.loadtxt(path, delimiter=',')`. It is an inspectable synthetic example, not a training data source. Full training and test scenes are regenerated at runtime.

## Limitations

- The training family is simple grayscale geometry, not natural photographs, text documents or real camera noise.
- Nonoverlapping patch reconstruction can create block boundaries and ringing-like edge errors. Fine details can be lost; retained noise can remain visible.
- At low noise, dimensionality reduction may make a clean-looking input worse. There is no automatic noise estimator or component selection.
- Only finite 64×64 grayscale arrays in [0,1] are supported. No RGB processing, arbitrary resolution, image upload, inpainting, hallucinated-detail recovery or super-resolution is included.
- Clean-reference quality metrics are available only because the experiment is simulated. They would require ground truth for real images.
- PNG export rounds to 8-bit pixels. Scores reported before export can differ slightly from scores on the decoded download.
- No public deployment, manual browser rendering audit or large-scale performance benchmark was performed.

Official APIs checked on 8 December 2026:

- [PCA: components, mean and transforms](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [SciPy Gaussian filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)
- [Streamlit image display](https://docs.streamlit.io/develop/api-reference/media/st.image)
- [Pillow Image.fromarray and PNG encoding](https://pillow.readthedocs.io/en/stable/reference/Image.html)

Start with [the learning guide](docs/LEARNING_GUIDE.md). Dependencies retain their own licenses.
