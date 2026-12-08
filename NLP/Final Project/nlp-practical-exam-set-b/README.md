# Airline Tweet Sentiment Analysis
### Natural Language Processing — Practical Examination Set B

## 1. Project Overview

This project develops an NLP-based sentiment analysis system
that identifies whether airline customer tweets express
Negative, Neutral or Positive sentiment.

The project uses the Twitter US Airline Sentiment dataset
and applies text preprocessing, feature extraction,
Word2Vec embeddings and machine-learning classification.

A Streamlit web application is also developed to allow
users to enter airline tweets and receive instant sentiment
predictions.

## 2. Project Objectives

- Understand Natural Language Processing fundamentals.
- Clean and preprocess raw airline tweets.
- Extract information using Regular Expressions.
- Apply Bag-of-Words, TF-IDF and N-Grams.
- Train CBoW and Skip-gram Word2Vec models.
- Build and compare four sentiment classifiers.
- Compare heuristic, TextBlob and Machine Learning approaches.
- Use POS tagging to identify common passenger complaints.
- Build and deploy a Streamlit sentiment analysis application.

## 3. Dataset Information

**Dataset:** Twitter US Airline Sentiment
**Video Link:** :-

**Source:** CrowdFlower / Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

**Dataset Size:** 3mb

**Target Column:** `airline_sentiment`

**Sentiment Classes:**
- Negative
- Neutral
- Positive


Negative tweet share: **Not available**

## 4. Project Steps

| Step | Topic | Techniques Used |
|---|---|---|
| 1 | NLP Fundamentals and Preprocessing | NLTK, RegEx, Tokenization, Stop Words, Lemmatization |
| 2 | Feature Extraction | Bag-of-Words, TF-IDF, N-Grams |
| 3 | Word Embeddings | Word2Vec, CBoW, Skip-gram, PCA |
| 4 | Sentiment Classification | Logistic Regression, Four Feature Methods |
| 5 | NLP Approaches and POS Tagging | Heuristic, TextBlob, NLTK POS Tagging |
| 6 | Streamlit Application | Joblib, Streamlit, Sentiment Prediction |
| 7 | Results and Submission | Model Comparison, Reflection, GitHub |

## 5. Technical Results

### Step 2 — Feature Extraction

_Complete Step 2 to populate these results._

### Step 3 — Word2Vec


| Model | Vocabulary Size |
|---|---:|
| CBoW | Not available |
| Skip-gram | Not available |

- Vector dimensions: 100
- Training epochs: 15
- Window size: 5
- Minimum word count: 3


### Step 4 — Sentiment Classification

**Selected Best Model:** Not available

_Complete Step 4 to populate model evaluation results._

### Step 5 — Sentiment Approach Comparison

_Complete Step 5 to populate approach comparisons._

## 6. Project Visualizations

## Notebook Visualizations

<!-- Image not generated yet: sentiment_distribution.png -->
<!-- Image not generated yet: airline_sentiment.png -->
<!-- Image not generated yet: negative_word_frequency.png -->
<!-- Image not generated yet: positive_word_frequency.png -->
### Word2Vec Pca

![Word2Vec Pca](outputs/plots/word2vec_pca.png)

### Model Comparison

![Model Comparison](outputs/plots/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](outputs/plots/confusion_matrix.png)

### Pos Nouns

![Pos Nouns](outputs/plots/pos_nouns.png)


## 7. Streamlit Application

The Streamlit application provides the following features:

- Text area to enter airline tweets.
- Sentiment classification into three categories.
- Probability chart for each sentiment.
- Extraction of Twitter mentions and hashtags.
- POS tagging of the entered tweet.
- Suggested action based on predicted sentiment.

**Streamlit Application URL:** Not deployed yet

## Streamlit Application Screenshots

<!-- Image not generated yet: streamlit_negative.png -->
<!-- Image not generated yet: streamlit_neutral.png -->
<!-- Image not generated yet: streamlit_positive.png -->
<!-- Image not generated yet: streamlit_sarcastic.png -->

## 8. Technologies Used

- Python
- Jupyter Notebook
- Pandas and NumPy
- NLTK
- Regular Expressions
- Scikit-learn
- Gensim
- TextBlob
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Git and GitHub

## 9. Project Folder Structure

```text
nlp-practical-exam-set-b/
│
├── data/
│   └── Tweets.csv
│
├── outputs/
│   ├── plots/
│   └── streamlit_screenshots/
│
├── NLP_Practical_Exam_SetB.ipynb
├── sentiment_pipeline.pkl
├── word2vec_skipgram.model
├── text_cleaner.py
├── app.py
├── requirements.txt
├── README.md
└── summary_report.md
```

## 10. Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd nlp-practical-exam-set-b
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the dataset from the Kaggle link in Section 3
and place `Tweets.csv` inside the `data` folder.

## 11. How to Run the Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

`NLP_Practical_Exam_SetB.ipynb`

Run all cells from beginning to end.

## 12. How to Run the Streamlit Application

Open the project directory in a terminal.

Run:

```bash
streamlit run app.py
```

On Windows, the following command can also be used:

```powershell
py -3.12 -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 13. Model Files

| File | Description |
|---|---|
| sentiment_pipeline.pkl | Saved sentiment classification pipeline |
| word2vec_skipgram.model | Trained Skip-gram word embeddings |
| text_cleaner.py | Reusable tweet preprocessing and feature transformation |
| app.py | Streamlit application |

## 14. Limitations and Future Improvements

- Sarcasm is difficult for traditional sentiment models to detect.
- Hinglish and code-mixed tweets may not be classified accurately.
- Neutral and mixed-opinion tweets can be difficult to distinguish.
- Word2Vec embeddings are trained on a relatively small dataset.
- The system could be improved with more labelled airline data,
  better linguistic processing and transformer-based models.

## 15. GitHub Repository

**Repository Name:** nlp-practical-exam-set-b

**Repository URL:** (https://github.com/Rajeshhh09/Machine-Learning/tree/main/NLP/Final%20Project/nlp-practical-exam-set-b)

** Video Link:- https://drive.google.com/file/d/1XK4G2CyRwXRfHL70gau0BSSwCsL_hXOk/view?usp=sharing **

## 16. Recorded Project Demonstration

The demonstration video will explain the NLP techniques,
model evaluation results and the working Streamlit application.

---

**Project:** Natural Language Processing — Airline Tweet Analytics

**Practical Examination:** Set B
