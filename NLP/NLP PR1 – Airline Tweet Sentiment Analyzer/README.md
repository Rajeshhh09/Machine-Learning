# Airline Tweet Sentiment Analyzer

An end-to-end NLP project that classifies airline tweets as **negative**, **neutral**, or **positive**. It uses the supplied `Tweets.csv` dataset, compares traditional text representations and sentiment methods, and includes a trained model with a Streamlit interface.

## Project contents

```text
app.py                         Streamlit interface
nlp_utils.py                   Shared cleaning, lexicon, VADER, and POS helpers
sentiment_model.joblib         Trained scikit-learn prediction pipeline
models/model_metadata.json     Training and model-selection metadata
dataset/Tweets.csv             Supplied airline-tweet dataset
notebooks/NLP_PR1.ipynb        Executed assignment notebook (Tasks 1–7)
notebooks/NLP_PR1.html         HTML export of the executed notebook
screenshots/app_prediction.png Actual model-prediction interface capture
screenshots/app_pos_tags.png   Actual POS-tagging interface capture
requirements.txt               Application/runtime dependencies
requirements-training.txt      Notebook and experiment dependencies
```

## Setup

## Video link :- https://drive.google.com/file/d/1GsIC76FZLdjwP6Icmz8u-SaT46qtSVcY/view?usp=sharing

From the project directory, create and activate a virtual environment and install both dependency sets:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-training.txt
python -m nltk.downloader vader_lexicon averaged_perceptron_tagger_eng
```

If PowerShell blocks activation, run the venv interpreter directly, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-training.txt
```

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Choose a sample tweet or enter your own text, then select **Heuristic**, **VADER**, or **Machine Learning**. The machine-learning option shows class probabilities. The POS section tags the current tweet.

The app loads the saved pipeline from `sentiment_model.joblib`. If the artifact is missing or needs to be retrained, execute the notebook as described below.

## Example code and output

You can also load the trained model directly from Python:

```python
import joblib

model = joblib.load("sentiment_model.joblib")
tweets = [
    "Thanks Delta, the crew was wonderful and the flight was smooth!",
    "I hate the long delay and lost luggage.",
    "My flight from Boston to New York leaves at 6 pm.",
]

for tweet in tweets:
    prediction = model.predict([tweet])[0]
    probabilities = model.predict_proba([tweet])[0]
    scores = ", ".join(
        f"{label}={probability:.4f}"
        for label, probability in zip(model.classes_, probabilities)
    )
    print(f"Tweet: {tweet}")
    print(f"Predicted sentiment: {prediction.title()}")
    print(f"Class probabilities: {scores}\n")
```

Output from the saved model:

```text
Tweet: Thanks Delta, the crew was wonderful and the flight was smooth!
Predicted sentiment: Positive
Class probabilities: negative=0.0004, neutral=0.0012, positive=0.9984

Tweet: I hate the long delay and lost luggage.
Predicted sentiment: Negative
Class probabilities: negative=0.9979, neutral=0.0011, positive=0.0010

Tweet: My flight from Boston to New York leaves at 6 pm.
Predicted sentiment: Neutral
Class probabilities: negative=0.3806, neutral=0.5715, positive=0.0478
```

## Notebook and reproducibility

Open `notebooks/NLP_PR1.ipynb` in Jupyter, or execute it from the project directory:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 .\notebooks\NLP_PR1.ipynb
```

To refresh the HTML export after executing the notebook:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to html .\notebooks\NLP_PR1.ipynb --output NLP_PR1.html --output-dir .\notebooks
```

The notebook loads the actual dataset and covers:

1. NLP concepts, dataset validation, and exploratory analysis.
2. Regex-based cleaning, token analysis, and sentiment vocabulary.
3. Airline-domain heuristic and NLTK VADER sentiment.
4. Bag-of-Words, TF-IDF, n-grams, and a manual TF-IDF check.
5. Training-only CBoW and Skip-gram Word2Vec experiments.
6. Classifier comparison and stratified cross-validation for model selection.
7. Penn Treebank POS tagging and a POS-filtered classifier comparison.

Text duplicates are removed before the stratified 80/20 split. Learned vectorizers and Word2Vec models use training tweets only; cross-validation selects the final classifier from the training split. The notebook saves the fitted pipeline and metadata.

## Verified model result

On the notebook's held-out test split, the selected **Bag-of-Words + Logistic Regression** pipeline achieved **79.73% accuracy** and **0.7412 macro-F1**. The model was selected by mean macro-F1 over five-fold stratified cross-validation on the training split. Results are generated from the provided dataset and are recorded in the executed notebook; they may vary if the data or experiment settings change.

## Screenshots

The following captures were taken from the running Streamlit application:

![Positive sentiment prediction and class probabilities](screenshots/app_prediction.png)

![POS tags for the sample tweet](screenshots/app_pos_tags.png)
