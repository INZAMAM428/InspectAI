# InspectAI

**Visual quality inspection for fixed-camera production lines** · [INZAMAM428](https://github.com/INZAMAM428)

Train on accepted parts, inspect a batch and see which regions differ from the reference. The local web app runs on a CPU without API keys. A synthetic washer batch opens automatically.

| Synthetic scratch | Detector overlay |
| --- | --- |
| ![Scratched washer](examples/original.png) | ![Score overlay for the same washer](examples/overlay.png) |

## Run locally

Use Python 3.12. On Windows, double-click **Start-Windows.cmd** and open **http://127.0.0.1:8000** when the server starts. The launcher creates a virtual environment in the project folder and installs the requirements.

For a manual setup, open a terminal in this directory.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

On macOS or Linux use the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The dashboard runs on [localhost](http://127.0.0.1:8000). Open [API documentation](http://127.0.0.1:8000/docs) for interactive endpoint examples. Use Ctrl+C to stop the server.

## Inspect your own parts

1. Select **Train model**. Choose 6–100 distinct good images of one product from the same camera. Aim for at least 30 varied examples and avoid near-duplicates.
2. Choose **Inspect images** and select up to 24 previously unseen parts. Each request accepts up to 80 MB total. Use PNG, JPEG, WebP or BMP files with at least 32 pixels per side and at most 16 megapixels.
3. Compare the original and heatmap. A score above the displayed limit requests review. Red areas indicate strong differences. Adjust the threshold multiplier and press **Apply** to rescore the batch.
4. Export CSV for triage, JSON for region coordinates or PNG for the selected overlay. Save reports before replacing the batch. Region coordinates are [left, top, right, bottom] on the normalized 256 × 256 image with exclusive right and bottom edges.

Uploaded models are temporary. The local process retains the last eight models in memory. Reloading the page resets the selected model. For a reusable model, follow the command-line workflow below.

## How the detector works

- Resize each part to a square, then compute brightness, contrast, two gradient and two color features at two scales on a 32 × 32 grid.
- Learn the median and robust spread for each location from good images. Reserve roughly one third of the good images for calibration. No defect labels are used to fit the model.
- Compute standardized deviations, smooth them spatially and use the highest patch response as the image score. The default threshold is the calibration set's 95th percentile. Small calibration sets and camera drift can cause more false alarms than this percentile suggests.
- Group adjacent above-limit patches into regions. The score has no probability interpretation.

## Reproducible experiment

Run these commands inside the virtual environment.

```bash
python -m unittest -v
python evaluate.py
```

The [recorded run](benchmark.json) uses generated steel washers. Seeds 0–31 train the detector, 32–47 calibrate it and 100–195 form a separate test set. The 96 test images contain 48 good parts and 48 simulated scratches, pits or stains.

| Method | Image AUROC |
| --- | ---: |
| Spatial robust detector used by the app | 0.9848 |
| Neural autoencoder, 12 → 24 → 4 → 24 → 12 | 0.8893 |
| Mean absolute residual | 0.6137 |

The spatial detector achieved 0.9848 average precision and 0.9963 patch AUROC. At the default threshold it flagged 48 of 48 simulated defects and 8 of 48 good parts. The latter is a 16.7% false-alarm rate. A patch is positive if any pixel in its 8 × 8 cell belongs to the defect mask. Patch AUROC measures grid localization, not full-resolution segmentation.

These measurements cover one synthetic generator. Real industrial performance remains unverified. The autoencoder is an experimental comparison trained on normal patch descriptors. The app uses the stronger spatial model for this experiment.

## Evaluate a real category and persist the model

Supply your own permitted dataset. For example, arrange one product category using this layout. The test set must contain both good and defective images for evaluation.

```text
data/washer/
  train/good/
  test/good/
  test/scratch/
  ground_truth/scratch/001_mask.png
```

For test/scratch/001.png, provide the corresponding optional binary mask shown above. Patch metrics are omitted if masks are missing. Keep the same physical part and its near-duplicates in a single split.

```bash
python evaluate.py --category data/washer --save-model washer.npz
```

In PowerShell run the following in an activated environment.

```powershell
$env:INSPECT_MODEL = "washer.npz"
python app.py
```

On Linux or macOS use `INSPECT_MODEL=washer.npz python app.py`. Only load trusted model files. No third-party training images or weights are included.

## Operational limits

Use a consistent camera position, crop, orientation, lighting and aspect ratio. Shifts, shadows and reflections can trigger alerts. Tiny defects can disappear during resizing. Validate on a representative independent dataset and review flagged images manually before making production decisions. Run this single-user tool on loopback only. Uploaded files may be temporarily spooled to disk by the web framework. Reports and downloaded images stay wherever you save them.

## Development

The HTTP and model tests use Python unittest. The optional browser smoke test requires Playwright, Chromium and a running local server on port 8000. On Linux, install with `python -m pip install playwright` and `python -m playwright install chromium`, then run `python browser_test.py`. The browser test uses temporary synthetic image files and saves dashboard.png.
