# Project Progress

## Recovery audit — 2026-12-03

- **Last verifiably completed phase:** Project scaffolding and source authoring. No prior Agent conversation or progress log was available, and no completed runtime phase can be verified.
- **Last completed task:** A 30-cell notebook was authored for EDA, regex/text cleaning, heuristic and VADER sentiment, BoW/TF-IDF, CBoW/Skip-gram Word2Vec, classifier selection and saving, and POS tagging.
- **Exact stopping point:** The notebook has not been executed. All 30 cells have no execution count or outputs. Resume by resolving notebook runtime dependencies and executing the existing notebook.
- **Existing project files:** `app.py`, `nlp_utils.py`, `README.md`, `requirements.txt`, `requirements-training.txt`, `_build_notebook.py`, `notebooks/NLP_PR1.ipynb`, and `dataset/Tweets.csv`.
- **Partial work:** The notebook is authored but unexecuted. The Streamlit app is authored but has no model artifact to load. README still has a screenshot placeholder and generic run instructions.
- **Missing deliverables:** Saved model/metadata, executed notebook outputs and HTML export, and verified current application screenshots. `models/` is empty; `screenshots/` contains only the pre-existing `output.png`, whose origin has not been verified.
- **Errors found during recovery:** No historical errors were available. The project venv failed to import `nbclient` during the audit, so notebook execution tooling is currently unavailable there.

## Task status

| Task | Status | Evidence / next action |
|---|---|---|
| Project scaffolding and dataset presence | Complete | Actual `dataset/Tweets.csv` is present. |
| Notebook source for Tasks 1–7 | Executed, output verified | All 18 code cells have sequential execution counts, outputs, and no error outputs. |
| Feature extraction and Word2Vec experiments | Executed, output verified | BoW/TF-IDF experiments and both embedding workflows produced outputs. |
| Classification and model comparison | Executed, output verified | Training-only CV selected BoW + Logistic Regression; held-out accuracy 0.7973 and macro-F1 0.7412. |
| POS tagging | Executed, output verified | NLTK tagging and POS-filtered comparison ran; POS-filtered macro-F1 0.7153 vs full-text TF-IDF 0.7358. |
| Final sentiment model | Trained and saved | `sentiment_model.joblib` and `models/model_metadata.json` exist; prediction/probability smoke tests passed. |
| Streamlit application | Verified | Machine Learning prediction, normalized three-class probability chart, and NLTK POS tagging work in the live app. |
| Notebook HTML export | Complete | `notebooks/NLP_PR1.html` exported after clean notebook execution. |
| README and requirements | Complete | README documents setup, execution, measured results, model paths, and actual UI screenshots; dependency versions are pinned. |
| Final validation | Complete | Notebook, HTML, model/helper smoke checks, app health, screenshots, and `pip check` passed. |

## Work log

### 2026-12-03 — Recovery audit

- **Files modified:** `PROJECT_PROGRESS.md` (created).
- **Commands executed:** Workspace/file inventory, git status, notebook cell-state summary, dataset/artifact inventory, and project venv import check.
- **Results:** Dataset exists; notebook has 30 unexecuted cells; `models/` is empty; only pre-existing `screenshots/output.png` exists; project venv cannot import `nbclient`.
- **Remaining errors:** Notebook runtime dependency availability is unresolved.
- **Next task:** Resolve notebook execution dependencies, then run the existing notebook and repair any failures before continuing to application screenshots, HTML export, documentation, and final validation.

### 2026-12-03 — Restore notebook runtime

- **Files modified:** None.
- **Commands executed:** `.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-training.txt`; project-venv import and Jupyter kernel checks.
- **Results:** All declared application/training dependencies import successfully, including `nbclient 0.10.2`, `nbconvert 7.16.6`, `gensim 4.3.3`, and Streamlit; a `python3` kernel is available in the project venv.
- **Remaining errors:** None at this step.
- **Next task:** Execute the existing notebook and repair any runtime failures.

### 2026-12-03 — Execute notebook and train model

- **Files modified/generated:** `notebooks/NLP_PR1.ipynb` (executed outputs), `sentiment_model.joblib`, `models/model_metadata.json`, and four new EDA/Word2Vec plots in `screenshots/`.
- **Commands executed:** `.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 .\notebooks\NLP_PR1.ipynb`; direct clean `nbclient` execution with assertions; notebook output inspection; model/helper smoke checks; Python compilation for `app.py` and `nlp_utils.py`.
- **Results:** Notebook conversion and clean re-execution returned exit code 0; all 18 code cells have sequential counts, outputs, and no error outputs. Actual dataset has 14,640 rows before deduplication and 14,427 after; stratified split is 11,541/2,886. Five-fold CV selected BoW + Logistic Regression; held-out accuracy 0.7973 and macro-F1 0.7412. POS-filtered macro-F1 is 0.7153 vs full-text TF-IDF 0.7358. Model supports all three classes, returns normalized probabilities, and smoke predictions matched positive/negative/neutral examples. Python compilation passed.
- **Remaining errors:** None from notebook or model validation. The app has not yet been launched or captured.
- **Next task:** Test the Streamlit app and capture its rendered UI; export HTML afterward.

### 2026-12-03 — Streamlit application smoke test

- **Files modified/generated:** None. A temporary browser capture exposed an app rendering error and will be replaced after the fix.
- **Commands/actions:** Launched `streamlit run app.py` in the project venv; checked `/_stcore/health` with curl; submitted the positive example through the browser using Machine Learning.
- **Results:** Health endpoint returned HTTP 200; model loaded and predicted Positive. Rendering the class-probability chart failed with `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`.
- **Remaining errors:** PyArrow/NumPy dependency incompatibility on the chart path.
- **Next task:** Check installed PyArrow version, pin a compatible version in runtime requirements, install it, restart Streamlit, and retest before keeping a screenshot.

### 2026-12-03 — Fix chart dependency compatibility

- **Files modified:** `requirements.txt` (added `pyarrow==18.1.0` to match pinned NumPy 1.26.4).
- **Commands executed:** Stopped the Streamlit process; confirmed the installed PyArrow was 26.0.1; `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- **Results:** PyArrow 18.1.0 installed successfully. It supports the existing NumPy 1.26.4 pin.
- **Remaining errors:** Streamlit must be restarted and its probability chart retested; the previous screenshot showed the error and is not final.
- **Next task:** Restart the app, verify the chart and POS UI paths, then capture the final screenshot.

### 2026-12-03 — Validate and capture Streamlit

- **Files modified/generated:** `requirements.txt`; `screenshots/app_prediction.png`; `screenshots/app_pos_tags.png`.
- **Commands/actions:** Installed pinned PyArrow 18.1.0; restarted Streamlit; checked health endpoint (HTTP 200); used the browser to submit a real model prediction, inspect its probability chart, and run POS tagging.
- **Results:** Machine Learning returned Positive for the positive sample and rendered the 3-class chart without the previous ImportError. POS tags rendered actual word/tag pairs. Two browser screenshots were saved in the project folder.
- **Remaining errors:** None observed on either tested UI path.
- **Next task:** Export the executed notebook to HTML, then complete README and final validation.

### 2026-12-03 — Export notebook and document project

- **Files modified/generated:** `notebooks/NLP_PR1.html`; `README.md`; refreshed `screenshots/app_prediction.png`.
- **Commands executed:** `python -m jupyter nbconvert --to html .\notebooks\NLP_PR1.ipynb --output NLP_PR1.html --output-dir .\notebooks`; artifact-size and notebook-integrity checks.
- **Results:** HTML export succeeded (approximately 0.9 MB); notebook still has 18 sequentially executed code cells and zero errors. README now documents install/run/reproduce commands, verified holdout metrics, and the real screenshots. Screenshots exist and show the actual model and POS app states.
- **Remaining issues:** HTML export reports that alternative text is missing on nine notebook plot images; export still succeeds. Run final consistency checks for paths, model loading, docs, and runtime dependencies.
- **Next task:** Perform final validation, inspect the final working tree, and update this log with exact results.

### 2026-12-03 — Final validation

- **Files modified/generated:** `PROJECT_PROGRESS.md` (final status); no project outputs removed.
- **Commands executed:** Final assertions for notebook execution counts and errors, model metadata, screenshots, README contents, and HTML metric output; three-class prediction/probability and NLP helper smoke checks; Python compilation; `pip check`; Streamlit health request.
- **Results:** All 18 notebook code cells have execution counts 1–18 with no error outputs. Model predictions for positive, negative, and neutral examples matched expected labels and probabilities summed to 1.0. App and helper files compile; `pip check` reports no broken requirements; Streamlit health endpoint returned HTTP 200. HTML, model, metadata, and both actual screenshots are present and validated. The working Streamlit process was stopped after testing.
- **Remaining errors:** No functional errors. `nbconvert` emits a non-fatal accessibility warning for nine plot images lacking descriptive alternative text.
- **Next task:** None; project implementation and final validation are complete.

### 2026-12-03 — Add model code and output to README

- **Files modified:** `README.md`; `PROJECT_PROGRESS.md`.
- **Commands executed:** Ran the documented three-example model prediction snippet against `sentiment_model.joblib`; checked README text.
- **Results:** Added executable Python code for loading the saved model, printing class probabilities, and the actual output for positive, negative, and neutral tweets. The listed probabilities came directly from the saved model.
- **Remaining errors:** None.
- **Next task:** None.
