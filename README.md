# GeoReason

**Satellite image change detection and visual question answering**  
ACM India Winter School 2026 · IIIT Allahabad · Multimodal and Reasoning-Aware Generative AI

GeoReason compares two aligned images of the same place taken at different times. It marks likely changes, estimates how much of the image changed, and checks whether it can reliably name one dominant region. Users can inspect the evidence and ask questions in a Flask dashboard.

For example, a new roof appears in the upper left of one demonstration pair. The detector marks 1,948 of 65,536 pixels as changed (2.97%). All five alignment checks select the upper-left grid cell. In a second example, roads and buildings appear across the scene. GeoReason reports 37.13% change and withholds a single location.

[Setup](#setup) · [First analysis](#first-analysis) · [Architecture](#architecture) · [Experiments](#experiments) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing)

## Integration build
Use a separate Python 3.12 environment. The updated forest requires scikit-learn 1.9.1. Run `python -m pytest -q -rs` at the repository root. Docker serves the forest only. The comparison page shows unavailable models without substituting predictions.

Local optional detectors require compatible PyTorch and torchvision. Supply trusted tensor-only checkpoints at `models/siamese_resnet34/siamese_resnet34.pt` and `models/bit/best_ckpt_levir_mci.pt` (or `best_ckpt.pt`). BIT also needs the matching upstream `BIT_CD/models/networks.py`, its repository and dependencies including einops. These assets are absent from PR #1. Run the three neural tests with matching assets before release.

Cloud VQA starts off. If enabled during analysis, GeoReason sends both images, an overlay, evidence and metadata including notes to Groq. A cached summary can answer predefined questions locally. Other follow-ups can send context and the question. Explicit caption generation uses the stored images. Keep private material out of cloud requests.

## What you need

| Goal | Required |
|---|---|
| Run the dashboard with your own images | Python environment, Flask secret, trained model and matching model configuration |
| Try the four demonstration pairs | Dashboard plus eight local sample images |
| Ask about percentages, pixels or location | An active analysis session |
| Ask what appeared visually | Groq API key, access to a compatible vision model, internet and explicit user consent |
| Reproduce training and evaluation | Indexed LEVIR-MCI subset with masks and the training scripts |

The Random Forest runs on a CPU. You do not need CUDA, a local GPU, or a local language model. Cloud visual reasoning sends data outside the application. Keep it disabled for images you cannot share.

## Setup

### 1. Clone the project

Install Git and either Miniforge/Conda or Python 3.12. On Windows, use a Conda-enabled terminal for the Conda steps. Accept your invitation first if the repository is private.

```bash
git clone https://github.com/NeuralBishal/GeoReason.git
cd GeoReason
git status
git ls-files app.py config.py requirements.txt .env.example models training/dataset_index.json
```

Run all remaining commands from the GeoReason directory. If you already have a clone, open that directory instead. If app.py or requirements.txt is missing, check the branch and confirm that the latest application changes have been pushed.

### 2. Create an isolated environment

**Option A · Conda** (used by the team)

```bash
conda create -n georeason python=3.12 pip -y
conda activate georeason
```

**Option B · Python venv** (choose one platform)

macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

In VS Code, run **Python: Select Interpreter** and choose the environment you just created. Activate it again whenever you open a new terminal.

### 3. Install and verify dependencies

```bash
python --version
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys, flask, dotenv, numpy, scipy, sklearn, joblib, cv2, PIL, groq; print(sys.executable); print('scikit-learn', sklearn.__version__)"
```

Use the repository’s requirements file for installation. If the Groq import alone fails, the team tested `python -m pip install groq==1.7.0`. Add any missing dependency to the shared requirements file in a pull request.

| Packages | Role |
|---|---|
| Flask, Jinja, python-dotenv | HTTP routes, HTML templates and environment configuration |
| NumPy, SciPy, OpenCV, Pillow | Pixel arrays, neighbourhood statistics, image processing and PNG output |
| scikit-learn, joblib | Classifier training, evaluation and model storage |
| pandas, Matplotlib, seaborn, tqdm | Experiment tables, figures and progress reporting |
| requests, huggingface-hub | HTTP tests and dataset access |
| groq | Hosted image interpretation |
| pytest | Automated tests where present |

The team’s reference run used Python 3.12.16, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2, OpenCV 5.1.0 and scikit-learn 1.9.1. These are recorded versions from one machine. Match the training environment when loading a saved model, especially scikit-learn. Retrain locally if the versions are incompatible.

### 4. Configure your private environment

Create a local copy of the template and generate a random Flask signing key. These commands preserve an existing file and an existing nonempty key.

```bash
python -c "from pathlib import Path; import shutil; p=Path('.env'); p.exists() or shutil.copyfile('.env.example', p)"
python -c "import secrets; from dotenv import dotenv_values, set_key; dotenv_values('.env').get('SECRET_KEY') or set_key('.env','SECRET_KEY',secrets.token_hex(32))"
git check-ignore .env
```

The last command should print `.env`. If it does not, check that the file is ignored and untracked before committing. Never paste keys into a pull request, screenshot, browser script or chat.

Open `.env` in your editor. Keep the generated secret and use the names in `.env.example` and `config.py` for your checkout.

| Setting | What to enter |
|---|---|
| `SECRET_KEY` | Keep the generated value. Flask uses it to sign sessions. |
| `GROQ_API_KEY` | Your own key from the [Groq console](https://console.groq.com/keys) for visual questions. Leave empty for local testing if supported by your checkout. |
| `GROQ_MODEL` | The team tested `qwen/qwen3.8-27b`. Confirm image input is supported on your account. |
| `GROQ_REASONING_MODEL` | The team configured `openai/gpt-oss-120b` for optional reasoning. The demonstrated workflow does not require it. |
| `ENABLE_ADVANCED_REASONING` | Keep false for the baseline. |
| `FLASK_DEBUG` | Enable only for local debugging. Disable for any shared server. |

Check effective settings without printing credentials.

```bash
python -c "from config import Config; Config.initialize_directories(); print('Secret configured', bool(Config.SECRET_KEY)); print('Groq key configured', bool(Config.GROQ_API_KEY)); print('VQA enabled', Config.ENABLE_VQA); print('Vision model', Config.GROQ_MODEL); print('Port', Config.PORT)"
```

The secret must be configured. A configured API key alone does not prove the provider accepts requests. The team tested application startup with a valid key. If keyless startup fails, see [Troubleshooting](#troubleshooting).

### 5. Check the model before starting Flask

```bash
python -c "from pathlib import Path; print([(f, Path(f).is_file()) for f in ('models/random_forest.joblib','models/model_config.json')])"
```

**If both files exist** and came from a trusted team source, skip to step 6. Only load trusted joblib artifacts. Keep the model and JSON from the same training run together.

**If either file is missing**, obtain both from the team or build them locally. First check for `training/dataset_index.json` and `training/download_dataset.py`. With the indexed downloader in place, run the following commands.

```bash
python -m training.download_dataset
python -c "from pathlib import Path; p=Path('data/raw/LEVIR-MCI'); groups=[{f.name[len(d)+1:] for f in (p/d).glob(d+'_*.png')} for d in ('A','B','label')]; print([len(g) for g in groups]); assert groups[0]==groups[1]==groups[2] and len(groups[0])==92, 'Check missing or extra pairs'"
python -m training.train_model
```

Expect 92 matching filenames in each group for this experiment. If the downloader is missing, empty or fails, obtain the same indexed subset from the team or extract the filenames listed in the index from [LEVIR-MCI](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI). Preserve the split names. Do not substitute the first 92 files. Training writes the model and JSON under `models/`. Back up any earlier run you need to keep.

### 6. Start the server

In terminal 1, leave this process running.

```bash
python app.py
```

Open [the dashboard](http://127.0.0.1:5000/) in your browser. In a second terminal, activate the same environment and check the server.

```bash
python -c "import requests; r=requests.get('http://127.0.0.1:5000/health',timeout=10); r.raise_for_status(); print(r.json())"
```

Look for `status: healthy` and `detection_engine: true`. Check [model information](http://127.0.0.1:5000/api/model-info) for 50 trees, 33 features and threshold 0.35. Use the port printed by Flask if yours differs. Stop the server with Ctrl+C. Restart after Python or environment changes.

## First analysis

1. Select two aligned images of the same footprint. Put the earlier image in **Before** and the later image in **After**. PNG, JPEG and WebP are supported. Stay below the 16 MiB combined upload limit.
2. Enter location and dates only if known. Click **Analyze changes**. Alternatively, choose a demonstration and it runs automatically.
3. Drag **Compare** to inspect the scene. Use **Overlay** and **Mask** to see which pixels the detector selected. **Probability** shows model scores, **Agreement** shows stability across shifts, and **Difference** shows visual differences that may include lighting changes.
4. Enable **Spatial grid** and ask “Where is the dominant change?” or “How reliable is this prediction?” These questions use stored evidence.
5. For shareable data, enable **cloud visual reasoning** and ask “What appeared in the upper left?” Check the description against the imagery. Leave cloud access off for local questions.

### Restore missing demonstration images

The sample images may be excluded from Git. If you have the indexed subset, save the following as `prepare_samples.py` in the repository root and run `python prepare_samples.py`. It copies eight images into the Flask static directory. Only do this for imagery you have permission to serve.

```python
from pathlib import Path
from shutil import copyfile

source = Path("data/raw/LEVIR-MCI")
target = Path("static/samples")
target.mkdir(parents=True, exist_ok=True)
samples = {"building": 32, "residential": 4, "urban": 18, "unchanged": 1}
for sample, number in samples.items():
    for folder, side in (("A", "before"), ("B", "after")):
        image = source / folder / f"{folder}_test_{number:06d}.png"
        copyfile(image, target / f"{sample}_{side}.png")
print("Prepared four demonstration pairs.")
```

| Demo | Test ID | Predicted area | Expected location outcome |
|---|---|---:|---|
| Isolated construction | 000032 | 2.97% | Upper left, 5/5 votes |
| Residential development | 000004 | 37.13% | Review, agreement unavailable |
| Urban expansion | 000018 | 30.11% | Lower left |
| Unchanged landscape | 000001 | 0.00% | No significant change |

These are predictions from the reference model. For example, the annotation for 000032 covers 2.68%. The model finds the main building but also flags a few extra patches.

## Architecture

The application separates measurement, location checks and language generation. A user can inspect the detector’s results before deciding whether to send images to a cloud model.

```mermaid
flowchart TD
    A["Browser dashboard"] --> B["Flask analysis route"]
    B --> C["Validate and resize both RGB images"]
    C --> D["Original pair and four shifted pairs"]
    D --> E["33 features per sampled pixel"]
    M["Saved Random Forest"] --> F["Score pixels and threshold masks"]
    E --> F
    F --> G["Original mask and area"]
    F --> H["Grid voting and disagreement"]
    G --> I["Structured evidence"]
    H --> I
    I --> J["Session with images and results"]
    J --> K["Dashboard visualizations"]
    A --> L["Flask chat route"]
    J --> L
    L --> N{"Question type"}
    N -->|Measurement| O["Local evidence answer"]
    N -->|Visual| P{"Cloud permission"}
    P -->|No| Q["Ask for consent"]
    P -->|Yes| R["Groq vision model"]
    R --> S["Combine interpretation with measured evidence"]
    I --> S
```

### Where to read the code

| Path | Responsibility |
|---|---|
| `app.py`, `config.py` | Start Flask, load settings, initialize services and register routes |
| `routes/main_routes.py` | Dashboard, health and model information |
| `routes/analysis_routes.py` | Accept image pairs, select detector (`rf`, `siamese`, `bit`), compare models (`/api/compare-models`), and manage analysis records |
| `routes/chat_routes.py` | Route questions, suggestions and history |
| `utils/validators.py`, `utils/image_utils.py` | Validate uploads, process images and build visualizations |
| `core/change_detection.py`, `core/perturbation.py` | Run the default Random Forest detector, alignment check, and controlled shifts |
| `core/bit_detection.py`, `core/siamese_detection.py` | Optional BIT Transformer and Siamese ResNet34 detectors alongside RFC |
| `core/evidence_fusion.py` | Prepare structured measurements and prompt context |
| `services/session_service.py` | Keep analyses and chat history scoped to the browser session |
| `services/vqa_service.py`, `services/vlm_service.py`, `services/response_service.py` | Answer locally, call the vision model when permitted and assemble responses |
| `templates/base.html`, `templates/dashboard.html` | Page layout and controls |
| `static/css/style.css`, `static/js/` | Styling, uploads, comparison viewer and chat interactions |
| `training/`, `training/results/` | Dataset preparation, experiments, `train_bit.py` (6k/2k/2k LEVIR-MCI), tables and figures |
| `models/` | Trained classifiers: `random_forest.joblib` (RFC), `models/bit/`, and `models/siamese_resnet34/` |

### How the detector works

**1. Prepare the pair.** The application processes RGB images at 256 × 256. Corresponding pixels should represent the same ground location. Resizing does not align different viewpoints.

**2. Describe each pixel in context.** Each date contributes 11 features. These include red, green, blue, the range across channels, green minus red, and local mean and standard deviation in 5 × 5, 17 × 17 and 35 × 35 windows. The model also receives 11 signed differences (after minus before). The resulting 33 values describe colour, texture and direction of change.

**3. Classify change.** A 50-tree Random Forest learns from 72,000 sampled training pixels. The validation sweep selected 0.35 as the change score threshold. The binary mask marks predicted changes. The displayed area is 100 times the changed pixel count divided by the total pixel count. It measures a fraction of the resized image. Physical area requires geographic scale.

**4. Check location stability.** Keep the earlier image fixed. Run the later image in its original position and shifted two pixels left, right, up and down. Divide each eligible mask into a 3 × 3 grid and find the cell with the most changed pixels. The reporting range is 0.5% to 35% changed area.

| Decision | Meaning |
|---|---|
| No significant change | All five masks fall below the minimum reporting area. Small changes may still exist. |
| Exact | At least four predictions select the same grid cell. “Exact” refers to grid resolution. |
| Regional | Votes support a broader row or column when a single cell lacks enough support. |
| Review | Evidence is insufficient, inconsistent or too widespread for one location. |

**5. Explain the result.** The local engine supplies counts, percentages and voting evidence. The optional vision model describes objects and appearance. An image interpretation can be wrong even when the arithmetic is correct. Five matching votes mean the location survived these shifts. They do not establish 100% accuracy. An unavailable agreement score means there was no usable vote statistic.

### Why Random Forest?

The task requires a changed/unchanged decision at each location. We had labelled masks, a small image subset and a short development window. Random Forest handles interactions between colour and neighbourhood statistics, trains quickly on CPU and produced a 2.71 MiB artifact. It had the highest validation F1 among the five tested methods.

SimCLR and CLIP could provide learned representations for a future detector. They would need an additional localization method and evaluation. YOLO could address a different question about individual objects. We did not benchmark those systems or train a deep segmentation network.

## Experiments (previous Random Forest checkpoint)

These historical scores do not evaluate the updated PR #1 model. Repeat on the shared holdout before making accuracy claims.

### Dataset and split

We used **92 pairs from LEVIR-MCI**. Each pair has an earlier image, a later image and a reference mask. The project also stores caption metadata. The Random Forest learns from mask labels. The dashboard uses generated visual descriptions separately.

```text
data/raw/LEVIR-MCI/
  A/A_test_000032.png
  B/B_test_000032.png
  label/label_test_000032.png
  captions.json
```

| Split | Pairs | With change | Without change | Changed pixels |
|---|---:|---:|---:|---:|
| Train | 48 | 32 | 16 | 8.38% |
| Validation | 12 | 4 | 8 | 2.15% |
| Development test | 32 | 6 | 26 | 4.41% |

Preserve the filename-based split before sampling pixels. Neighbouring pixels from one scene are correlated. Randomly splitting individual pixels across training and testing would give a misleading evaluation.

### Reproduce the runs

Run from the project root after preparing the data. Training replaces the active saved model. Skip that command if you only want to evaluate an existing artifact.

```bash
python -m training.explore_dataset
python -m training.train_model
python -m training.evaluate_model
python -m training.compare_models
python -m training.ablation_study
python -m training.robustness_analysis
python -m training.evaluate_voting
```

Inspect `training/results/evaluation_summary.json`, `training/results/robustness_summary.csv`, `training/results/voting_summary.csv` and the figures under `training/results/figures/`. Record the commit, environment, data index and model settings when sharing results.

### Detection results

Precision asks how many predicted change pixels were correct. Recall asks how many annotated change pixels were found. F1 balances both. Intersection over union (IoU) measures the overlap of predicted and annotated change divided by their union.

| Method | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Random Forest | 83.21% | 78.75% | 80.92% | 67.95% |
| Weighted Random Forest | 79.93% | 79.43% | 79.68% | 66.22% |
| Extra Trees | 85.11% | 72.39% | 78.24% | 64.25% |
| Logistic Regression | 71.40% | 66.53% | 68.88% | 52.53% |
| Pixel difference | 19.67% | 14.41% | 16.63% | 9.07% |

The Random Forest achieved 98.36% pixel accuracy. Predicting every pixel as unchanged would already score 95.59%, so F1 and IoU are more informative. Six unchanged pairs had some false pixels, but none reached the 0.5% reporting threshold.

**Feature ablation.** Using both dates without explicit differences scored 78.77% F1. Adding the differences raised F1 by 2.15 percentage points. RGB alone scored 77.35%, texture alone 62.27% and the later image alone 71.08%. The strong later-image score warrants testing on more diverse scenes.

**Alignment stress test.** We made 544 predictions over 32 pairs. Each nonzero shift was tested in four directions. An eight-pixel border was excluded for every condition, which explains the difference from full-image F1.

| Shift | 0 px | 1 px | 2 px | 4 px | 8 px |
|---|---:|---:|---:|---:|---:|
| F1 | 81.85% | 81.42% | 80.32% | 76.31% | 65.47% |

**What the contribution demonstrates.** GeoReason uses these perturbations to decide how specifically to describe a location and when to request review. Baseline, exact voting and adaptive voting each answered 4 of 6 changed scenes correctly and withheld the other two. No regional fallback was exercised on this subset. The experiment demonstrates the mechanism, with no measured improvement over baseline. Synthetic shifts test alignment sensitivity. They cannot establish how changing a satellite’s viewing angle affects accuracy.

The same development set was examined repeatedly. A larger untouched evaluation set is needed before claiming generalization. These results cover change detection and localization. They do not measure the factual accuracy of generated captions.

## API and session behaviour

| Method | Endpoint | Use |
|---|---|---|
| POST | `/api/compare-models` | Run available detectors |
| POST | `/api/chat/caption` | Generate a caption with explicit permission |
| GET | `/api/report/<analysis_id>/pdf` | Download PDF |
| GET | `/api/report/<analysis_id>` | JSON or ?format=markdown |
| GET | `/health` | Check service readiness |
| GET | `/api/model-info` | Inspect model configuration |
| POST | `/api/analyze` | Upload multipart fields `before` and `after` |
| GET | `/api/analysis/<analysis_id>` | Retrieve the current session’s analysis |
| DELETE | `/api/analysis/<analysis_id>` | Remove an analysis |
| POST | `/api/chat` | Submit `analysis_id`, `question` and `allow_external` |
| GET | `/api/chat/history/<analysis_id>` | Read prior exchanges |
| GET | `/api/chat/suggestions` | Get suggested questions |

Use the same session cookie across requests. The development configuration retains up to 20 analyses in memory with a 30-minute expiry. Restarting Flask clears them. A different browser session cannot retrieve the analysis by ID alone.

### Local smoke test

With Flask running and the demonstration images prepared, save this as `smoke_test.py` and run `python smoke_test.py` in terminal 2. It uses local questions only and deletes the analysis it creates.

```python
from pathlib import Path
import requests

base = "http://127.0.0.1:5000"
samples = Path("static/samples")
with requests.Session() as client:
    with (samples / "building_before.png").open("rb") as a, \
         (samples / "building_after.png").open("rb") as b:
        response = client.post(
            base + "/api/analyze",
            files={"before": ("before.png", a, "image/png"),
                   "after": ("after.png", b, "image/png")},
            timeout=30,
        )
    response.raise_for_status()
    analysis_id = response.json()["analysis_id"]
    url = f"{base}/api/analysis/{analysis_id}"
    try:
        client.get(url, timeout=10).raise_for_status()
        assert requests.get(url, timeout=10).status_code == 404
        reply = client.post(base + "/api/chat", json={
            "analysis_id": analysis_id,
            "question": "How much has changed?",
            "allow_external": False,
        }, timeout=15)
        reply.raise_for_status()
        print(reply.json())  # Expect approximately 2.97% with the reference model
    finally:
        client.delete(url, timeout=10).raise_for_status()
    assert client.get(url, timeout=10).status_code == 404
```

## Troubleshooting

| Symptom | First check |
|---|---|
| Connection refused | Keep `python app.py` running in terminal 1. Verify the host and port with the health link. |
| Module import fails | Check `python -c "import sys; print(sys.executable)"` and reinstall requirements in that environment. |
| Missing secret | Confirm the file is named `.env` beside `config.py`. Repeat the configuration check and restart. |
| Startup fails without a Groq key | Check whether the VQA service creates a cloud client unconditionally. Configure your own valid key for the tested setup or defer client creation until an authorized visual request. |
| Model missing or incompatible | Restore both model files from the same run or retrain in the active environment. |
| Sample request returns 404 | Restore the eight images. Check the exact lowercase filenames in `static/samples/`. |
| HTTP 400 or 413 | Check both files, format, dimensions and combined upload size. |
| Visual question returns 403 | Cloud permission is off. Enable it only if you can share the pair and question. |
| Chat returns 404 | Use the original browser session or analyze again after expiry or restart. |
| Changes to the UI are missing | Hard-refresh with Cmd+Shift+R on macOS or Ctrl+Shift+R on Windows/Linux. |

## Contributing

Start with a small branch for one change. Replace the example name with your own.

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/viewer-zoom
# Edit and test your changes, then stage only the intended files
git status --short
git add static/js/comparison.js static/css/style.css
git diff --cached --stat
git commit -m "Add synchronized zoom to the comparison viewer"
git push -u origin feature/viewer-zoom
```

Open a pull request into `main`. Include what changed, how you tested it and a screenshot for UI work. For model changes, include the split, thresholds, F1, IoU and false alarms. Test at least one localized change, one widespread change and one unchanged scene.

### Before sharing a public deployment

- Disable debug mode and use a production WSGI server. Keep a single application process while sessions live in memory, or move sessions to shared storage before scaling.
- Configure deployment secrets separately. Exclude local secrets, uploads and training data from both Git and the Docker build context.
- Verify that both model files are packaged. Check permission to redistribute sample imagery before serving it publicly. Remove the selector if samples are unavailable.
- Add request limits and a cloud usage budget. Verify that local questions make no external calls and unauthorized visual requests are rejected.
- Treat Docker and Render deployment as planned work until a clean build passes the smoke test.

## Team

| Member | ACM Winter School ID |
|---|---|
| Bishal Majumdar | ACMWS26IIITA22 |
| Tanisha Kiran N | ACMWS26IIIT12 |
| Vinnakota Likhith Sai | ACMWS26IIIT16 |
| Yepuri Abhinav Kaushik | ACMWS26IIIT15 |
| Soham Balsaraf | ACMWS26IIIT17 |

## Dataset and related work

- [LEVIR-MCI dataset](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI) · Source of the image pairs, reference masks and caption metadata.
- [ViDi](https://vidi-benchmark.github.io/) · Identifying and describing visual differences.
- [Robust Change Captioning](https://arxiv.org/abs/1901.02527) · Describing changes when the camera moves.
- [Learning to Describe Differences Between Pairs of Similar Images](https://aclanthology.org/D18-1436/) · Language generation for similar image pairs.
- [Remote Sensing Image Change Captioning With Dual-Branch Transformers](https://levir.buaa.edu.cn/static/pdfs/2022_chenyang_liu_remote_dataset.pdf) · Related LEVIR-CC research. The experiments above use the LEVIR-MCI subset.
