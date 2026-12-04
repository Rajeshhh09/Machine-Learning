from pathlib import Path

import nbformat


cells = []


def markdown(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))


def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))


markdown(
    """
# NLP PR1 - Airline Tweet Sentiment Analyzer

This notebook completes Tasks 1-7 using the supplied CrowdFlower airline-tweet
dataset. All model experiments use one stratified holdout split; vectorizers and
Word2Vec models are fitted using training tweets only.

**Reproducibility:** `random_state=42`, `np.random.seed(42)`,
`test_size=0.2`, and `stratify=y`. Airline is used for EDA only.
"""
)

code(
    r"""
from pathlib import Path
import re
import sys
import time
from collections import Counter

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from IPython.display import display
from nltk.corpus import stopwords
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import (
    CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path.cwd()
if not (ROOT / "dataset" / "Tweets.csv").is_file():
    ROOT = ROOT.parent
assert (ROOT / "dataset" / "Tweets.csv").is_file(), "Run this notebook from the project or notebooks folder."
sys.path.insert(0, str(ROOT))
from nlp_utils import (
    NEGATION_WORDS, clean_text, doc_vector, heuristic_sentiment,
    pos_tag_text, tokenize_clean_text, vader_sentiment,
)

np.random.seed(42)
RANDOM_STATE = 42
LABEL_ORDER = ["negative", "neutral", "positive"]
SCREENSHOTS = ROOT / "screenshots"
SCREENSHOTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")
print("Project root:", ROOT)
print("Python/scikit-learn:", sys.version.split()[0], sklearn.__version__)
"""
)

markdown(
    """
## Task 1 - NLP Fundamentals and Exploratory Data Analysis

**Objective:** Introduce NLP and inspect the actual airline-tweet dataset.

**Expected output:** Beginner-friendly NLP notes, validated dataset summaries,
sentiment/airline/length plots, and five real examples of NLP challenges.
"""
)

markdown(
    """
### What NLP does

Natural Language Processing (NLP) helps computers work with human language.
Text is unstructured and ambiguous; NLP turns it into representations that
software can search, summarize, classify, or interpret.

**Applications:** email spam filtering; customer-support routing; search and
autocomplete; Indian-language voice assistants; and sentiment monitoring of
Indian e-commerce or public-service feedback.

| Common task | Purpose | Example |
|---|---|---|
| Tokenization | Split text into units | `flight delayed` -> two tokens |
| Normalization | Standardize text | lowercase and whitespace cleanup |
| Classification | Assign a category | positive / neutral / negative |
| Named entity recognition | Find names and places | airline, airport, city |
| Part-of-speech tagging | Mark grammatical roles | `late/JJ`, `arrived/VBD` |
| Information retrieval | Find relevant documents | search tweets about baggage |
| Machine translation | Translate between languages | Hindi to English |

### NLP approaches

| Approach | How it works | Strength / limitation |
|---|---|---|
| Rule-based | Handwritten patterns and lexicons | Easy to inspect; brittle to context |
| Classical machine learning | Sparse text features plus a classifier | Efficient and interpretable; limited semantics |
| Neural language models | Learned contextual representations | Powerful but outside this fundamentals project |

### NLP pipeline

`Raw tweet -> clean/normalize -> tokenize -> vectorize -> classify -> evaluate -> use prediction`

### Load, validate, and split the real dataset
"""
)

code(
    r"""
data = pd.read_csv(ROOT / "dataset" / "Tweets.csv")
required_columns = {"text", "airline_sentiment", "airline"}
assert required_columns.issubset(data.columns), f"Missing: {required_columns - set(data.columns)}"
data = data.dropna(subset=["text", "airline_sentiment", "airline"]).copy()
data["text"] = data["text"].astype(str)
data["airline_sentiment"] = data["airline_sentiment"].str.lower()
assert set(data["airline_sentiment"].unique()) == set(LABEL_ORDER)

print("Shape after required-field validation:", data.shape)
print("Missing values in required columns:")
display(data[["text", "airline_sentiment", "airline"]].isna().sum().to_frame("missing"))
duplicate_count = int(data["text"].duplicated().sum())
print("Duplicate tweet texts:", duplicate_count)
print("Five raw tweets:")
display(data[["text", "airline_sentiment", "airline"]].head())

# Remove duplicate tweet text before splitting to prevent copies crossing the split.
data = data.drop_duplicates(subset="text").reset_index(drop=True)
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["airline_sentiment"],
    test_size=0.2, random_state=RANDOM_STATE, stratify=data["airline_sentiment"],
)
print("Deduplicated shape:", data.shape)
print("Train/test sizes:", len(X_train), len(X_test))
print("Training class proportions:")
display(y_train.value_counts(normalize=True).reindex(LABEL_ORDER).rename("fraction").to_frame())
"""
)

code(
    r"""
sentiment_counts = data["airline_sentiment"].value_counts().reindex(LABEL_ORDER)
sentiment_summary = pd.DataFrame({
    "tweets": sentiment_counts,
    "percentage": (sentiment_counts / len(data) * 100).round(2),
})
display(sentiment_summary)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(x=sentiment_summary.index, y=sentiment_summary["tweets"], ax=axes[0])
axes[0].set(title="Tweet sentiment distribution", xlabel="Sentiment", ylabel="Tweets")
axes[0].tick_params(axis="x", rotation=15)
sentiment_summary["tweets"].plot.pie(
    ax=axes[1], autopct="%1.1f%%", startangle=90, ylabel="", legend=False,
)
axes[1].set_title("Sentiment share")
fig.tight_layout()
fig.savefig(SCREENSHOTS / "sentiment_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

by_airline = pd.crosstab(data["airline"], data["airline_sentiment"], normalize="index")
by_airline = by_airline.reindex(columns=LABEL_ORDER)
display(by_airline.round(3))
by_airline.plot(kind="bar", stacked=True, figsize=(11, 5), color=["#d95f5f", "#e7b84b", "#48a878"])
plt.title("Sentiment share by airline (EDA only)")
plt.xlabel("Airline")
plt.ylabel("Share of tweets")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

data["tweet_length"] = data["text"].str.len()
length_mean, length_median = data["tweet_length"].mean(), data["tweet_length"].median()
print(f"Tweet length in characters: mean={length_mean:.1f}, median={length_median:.1f}")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(data=data, x="tweet_length", bins=40, ax=axes[0])
axes[0].axvline(length_mean, color="red", linestyle="--", label=f"Mean {length_mean:.1f}")
axes[0].axvline(length_median, color="black", linestyle=":", label=f"Median {length_median:.1f}")
axes[0].legend()
airline_counts = data["airline"].value_counts()
sns.barplot(x=airline_counts.values, y=airline_counts.index, ax=axes[1])
axes[1].set(title="Tweet count by airline", xlabel="Tweets", ylabel="Airline")
fig.tight_layout()
fig.savefig(SCREENSHOTS / "dataset_eda.png", dpi=150, bbox_inches="tight")
plt.show()
"""
)

code(
    r"""
challenge_patterns = {
    "Negation": re.compile(r"\b(no|not|never|n't)\b", re.I),
    "Sarcasm / contrast": re.compile(r"\b(but|yeah right|love it when)\b", re.I),
    "Hashtag or mention": re.compile(r"[@#]"),
    "URL": re.compile(r"https?://|www\.", re.I),
    "Repeated punctuation / emphasis": re.compile(r"([!?])\1+|[A-Z]{3,}"),
}
challenge_examples = []
for challenge, pattern in challenge_patterns.items():
    match = data.loc[data["text"].str.contains(pattern, na=False), "text"]
    if not match.empty:
        challenge_examples.append({"NLP challenge": challenge, "Real dataset example": match.iloc[0]})
display(pd.DataFrame(challenge_examples))
"""
)

markdown(
    """
## Task 2 - Regular Expressions and Text Cleaning

**Objective:** Normalize tweet text while preserving useful words and negation.

**Expected output:** Regex demonstrations, raw/cleaned examples, empty-text
analysis, token/stopword statistics, sentiment vocabularies, and word plots.
"""
)

code(
    r"""
regex_examples = [
    ("URL", r"https?://\S+|www\.\S+", "See https://example.com/flight"),
    ("Mention", r"(?<!\w)@\w+", "Thanks @DeltaSupport"),
    ("Hashtag word", r"#([^\W\d_][\w'-]*)", "A #SmoothFlight today"),
    ("Number", r"\b\d+(?:[.,]\d+)*\b", "Gate 42, flight 1234"),
    ("Punctuation", r"[^\w\s'-]", "Wow!!! flight, delayed."),
    ("Whitespace", r"\s+", "too     much\\nspace"),
]
for name, pattern, sample in regex_examples:
    replacement = r"\1" if name == "Hashtag word" else " "
    print(f"{name:12} {sample!r} -> {re.sub(pattern, replacement, sample)}")

clean_examples = data["text"].head(8).to_frame("raw")
clean_examples["cleaned"] = clean_examples["raw"].map(clean_text)
display(clean_examples)
empty_after_cleaning = data["text"].map(clean_text).eq("")
print(f"Empty source tweets: {int(data['text'].str.strip().eq('').sum())}")
print(f"Tweets empty after cleaning: {int(empty_after_cleaning.sum())} / {len(data)}")

sample_tokens = tokenize_clean_text(data["text"].iloc[0])
stop_words = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS
filtered_tokens = [token for token in sample_tokens if token not in stop_words]
print("Tokens:", sample_tokens)
print("Stopword-filtered (negation retained):", filtered_tokens)
"""
)

code(
    r"""
train_frame = pd.DataFrame({"text": X_train, "sentiment": y_train})
tokens_by_sentiment = {
    label: [token for text in texts for token in tokenize_clean_text(text)]
    for label, texts in train_frame.groupby("sentiment")["text"]
}
token_counts = {
    label: Counter(token for token in tokens if token not in stop_words)
    for label, tokens in tokens_by_sentiment.items()
}
for label in LABEL_ORDER:
    print(f"Top 20 {label} tokens:")
    display(pd.DataFrame(token_counts[label].most_common(20), columns=["token", "count"]))

vocabulary = set(token for counts in token_counts.values() for token in counts)
all_train_tokens = [token for tokens in tokens_by_sentiment.values() for token in tokens]
print("Training vocabulary size:", len(vocabulary))
print("Training token count:", len(all_train_tokens))
print("Mean tokens per training tweet:", round(len(all_train_tokens) / len(X_train), 2))
print("Negation words retained in stopword list:", sorted(NEGATION_WORDS))

plot_words = []
for label in ("positive", "negative"):
    plot_words.extend(
        {"sentiment": label, "token": token, "count": count}
        for token, count in token_counts[label].most_common(15)
    )
word_plot = pd.DataFrame(plot_words)
fig, ax = plt.subplots(figsize=(11, 8))
sns.barplot(data=word_plot, x="count", y="token", hue="sentiment", ax=ax)
ax.set_title("Top 15 positive and negative training words")
fig.tight_layout()
fig.savefig(SCREENSHOTS / "top_sentiment_words.png", dpi=150, bbox_inches="tight")
plt.show()
"""
)

markdown(
    """
## Task 3 - Heuristic and VADER Sentiment

**Objective:** Compare a transparent airline-domain lexicon with NLTK VADER.

**Expected output:** Two-token negation examples, VADER threshold predictions,
holdout metrics/confusion matrices, and four real error examples.
"""
)

code(
    r"""
print("Positive domain words:", len(__import__("nlp_utils").POSITIVE_LEXICON))
print("Negative domain words:", len(__import__("nlp_utils").NEGATIVE_LEXICON))
for example in [
    "The crew was excellent and the flight was smooth.",
    "The flight was not good.",
    "The service was not at all good.",
    "The baggage service was terrible.",
]:
    print(example, "->", heuristic_sentiment(example))

nltk.download("vader_lexicon", quiet=True)
"""
)

code(
    r"""
def metric_row(y_true, y_pred, name):
    return {
        "approach": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

heuristic_predictions = [heuristic_sentiment(text) for text in X_test]
vader_results = [vader_sentiment(text) for text in X_test]
vader_predictions = [result["label"] for result in vader_results]
rule_metrics = pd.DataFrame([
    metric_row(y_test, heuristic_predictions, "Heuristic"),
    metric_row(y_test, vader_predictions, "VADER"),
])
display(rule_metrics.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, name, predictions in zip(
    axes, ["Heuristic", "VADER"], [heuristic_predictions, vader_predictions],
):
    sns.heatmap(
        confusion_matrix(y_test, predictions, labels=LABEL_ORDER),
        annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_ORDER,
        yticklabels=LABEL_ORDER, ax=ax,
    )
    ax.set(title=name, xlabel="Predicted", ylabel="Actual")
fig.tight_layout()
plt.show()

vader_errors = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": vader_predictions,
})
vader_errors = vader_errors[vader_errors["actual"] != vader_errors["predicted"]].head(4)
print("Four real VADER errors:")
display(vader_errors)
"""
)

markdown(
    """
## Task 4 - Bag-of-Words, TF-IDF, and N-Grams

**Objective:** Convert text into sparse numerical features and verify manual TF-IDF.

**Expected output:** Manual/vectorizer comparisons, training-only vocabularies,
unigram/bigram/trigram experiments, class-specific bigrams, and memory estimates.
"""
)

code(
    r"""
toy_documents = ["good flight good crew", "bad flight delay", "good service"]
toy_counts = [Counter(document.split()) for document in toy_documents]
toy_vocabulary = sorted(set().union(*(row.keys() for row in toy_counts)))
manual_bow = pd.DataFrame(
    [[row[word] for word in toy_vocabulary] for row in toy_counts],
    columns=toy_vocabulary,
)
print("Manual Bag-of-Words:")
display(manual_bow)

toy_cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
toy_count_matrix = toy_cv.fit_transform(toy_documents).toarray()
n_documents = toy_count_matrix.shape[0]
document_frequency = (toy_count_matrix > 0).sum(axis=0)
smoothed_idf = np.log((1 + n_documents) / (1 + document_frequency)) + 1
manual_tfidf = toy_count_matrix * smoothed_idf
row_norms = np.linalg.norm(manual_tfidf, axis=1, keepdims=True)
manual_tfidf = np.divide(manual_tfidf, row_norms, out=np.zeros_like(manual_tfidf, dtype=float), where=row_norms != 0)
toy_tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", smooth_idf=True, norm="l2")
sklearn_tfidf = toy_tfidf.fit_transform(toy_documents).toarray()
print("Manual TF-IDF equals scikit-learn:", np.allclose(manual_tfidf, sklearn_tfidf, atol=1e-12))
assert np.allclose(manual_tfidf, sklearn_tfidf, atol=1e-12)
print("Smoothed IDF = log((1 + N) / (1 + document frequency)) + 1.")
print("Smoothing prevents zero IDF; L2 normalization scales each non-zero row to unit length.")
"""
)

code(
    r"""
train_clean = X_train.map(clean_text)
test_clean = X_test.map(clean_text)
unigram_vectorizer = CountVectorizer()
X_train_bow = unigram_vectorizer.fit_transform(train_clean)
X_test_bow = unigram_vectorizer.transform(test_clean)
bow_nnz = X_train_bow.nnz
bow_total = X_train_bow.shape[0] * X_train_bow.shape[1]
print("Training-only BoW shape:", X_train_bow.shape)
print("BoW vocabulary size:", len(unigram_vectorizer.vocabulary_))
print(f"BoW sparsity: {100 * (1 - bow_nnz / bow_total):.2f}%")

ngram_rows = []
ngram_matrices = {}
for ngram in (1, 2, 3):
    vectorizer = CountVectorizer(ngram_range=(ngram, ngram))
    matrix = vectorizer.fit_transform(train_clean)
    ngram_matrices[ngram] = (vectorizer, matrix)
    ngram_rows.append({
        "gram": f"{ngram}-gram",
        "vocabulary": len(vectorizer.vocabulary_),
        "matrix shape": matrix.shape,
        "sparsity %": round(100 * (1 - matrix.nnz / np.prod(matrix.shape)), 2),
    })
display(pd.DataFrame(ngram_rows))

bigram_vectorizer, X_train_bigram = ngram_matrices[2]
bigram_terms = np.asarray(bigram_vectorizer.get_feature_names_out())
bigram_rankings = {}
for label in ("positive", "negative"):
    counts = np.asarray(X_train_bigram[y_train.to_numpy() == label].sum(axis=0)).ravel()
    indices = np.argsort(counts)[-15:][::-1]
    bigram_rankings[label] = pd.DataFrame({"bigram": bigram_terms[indices], "count": counts[indices]})
    print(f"Top 15 {label} bigrams:")
    display(bigram_rankings[label])

feature_rows = []
for limit in (1000, 3000, 5000, 10000):
    vectorizer = CountVectorizer(max_features=limit)
    matrix = vectorizer.fit_transform(train_clean)
    feature_rows.append({
        "max_features": limit,
        "actual vocabulary": len(vectorizer.vocabulary_),
        "matrix bytes (sparse)": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        "matrix bytes (dense int32)": matrix.shape[0] * matrix.shape[1] * np.dtype(np.int32).itemsize,
    })
feature_memory = pd.DataFrame(feature_rows)
display(feature_memory)
feature_memory.set_index("max_features")[["matrix bytes (sparse)", "matrix bytes (dense int32)"]].plot(
    kind="bar", figsize=(10, 4), logy=True,
)
plt.ylabel("Bytes (log scale)")
plt.title("Sparse vs dense training feature memory")
plt.tight_layout()
plt.show()
"""
)

markdown(
    """
## Task 5 - Word2Vec: CBoW and Skip-gram

**Objective:** Learn static word embeddings from training tweets only.

**Expected output:** CBoW/Skip-gram models using the assignment settings,
nearest words, cosine similarities, a PCA plot, and train/test document vectors.
"""
)

markdown(
    """
Word2Vec learns dense vectors from local word contexts. **CBoW** predicts a
center word from surrounding context; **Skip-gram** predicts surrounding words
from a center word. The center/context direction is reversed between them.
These vectors are static: a word has one vector regardless of sentence context.
"""
)

code(
    r"""
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

tokenized_train = [tokenize_clean_text(text) for text in X_train]
word2vec_models = {}
word2vec_times = {}
for name, sg in (("CBoW", 0), ("Skip-gram", 1)):
    started = time.perf_counter()
    model = Word2Vec(
        sentences=tokenized_train,
        vector_size=100,
        window=5,
        min_count=3,
        sg=sg,
        seed=42,
        workers=1,
        epochs=20,
    )
    word2vec_times[name] = time.perf_counter() - started
    word2vec_models[name] = model
    print(
        f"{name}: vocabulary={len(model.wv):,}, "
        f"training time={word2vec_times[name]:.2f}s, "
        f"vector_size={model.vector_size}, epochs={model.epochs}"
    )
"""
)

code(
    r"""
cbow = word2vec_models["CBoW"]
for query in ("flight", "service", "crew", "delay", "customer", "thanks"):
    if query in cbow.wv:
        print(query, "->", cbow.wv.most_similar(query, topn=5))
    else:
        print(query, "is not in the min_count=3 vocabulary")

similarity_pairs = [("flight", "delay"), ("crew", "service"), ("customer", "thanks")]
for first, second in similarity_pairs:
    if first in cbow.wv and second in cbow.wv:
        score = cosine_similarity(cbow.wv[first].reshape(1, -1), cbow.wv[second].reshape(1, -1))[0, 0]
        print(f"cosine({first}, {second}) = {score:.4f}")
    else:
        print(f"cosine({first}, {second}) unavailable: word missing from vocabulary")

frequent_words = cbow.wv.index_to_key[:60]
embedding_matrix = np.vstack([cbow.wv[word] for word in frequent_words])
coordinates = PCA(n_components=2, random_state=42).fit_transform(embedding_matrix)
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(coordinates[:, 0], coordinates[:, 1], alpha=0.7)
for word, (x, y) in zip(frequent_words, coordinates):
    ax.annotate(word, (x, y), fontsize=8)
ax.set_title("PCA of 60 frequent CBoW word vectors")
fig.tight_layout()
fig.savefig(SCREENSHOTS / "word2vec_pca.png", dpi=150, bbox_inches="tight")
plt.show()

train_doc_vectors = np.vstack([
    doc_vector(tokens, cbow) for tokens in tokenized_train
])
test_doc_vectors = np.vstack([
    doc_vector(tokenize_clean_text(text), cbow) for text in X_test
])
print("Averaged document-vector shapes:", train_doc_vectors.shape, test_doc_vectors.shape)
"""
)

markdown(
    """
## Task 6 - Text Classification and Model Selection

**Objective:** Compare sparse features and averaged Word2Vec using one untouched
stratified test set; select using training-only stratified cross-validation.

**Expected output:** Six measured classifier rows, rule baselines, macro-F1
chart, CV results, real misclassifications/error analysis, and a reloaded model.
"""
)

code(
    r"""
from sklearn.base import clone

classifier_results = []
classifier_predictions = {}
classifier_objects = {}

def fit_and_record(name, train_matrix, test_matrix, estimator):
    started = time.perf_counter()
    estimator.fit(train_matrix, y_train)
    elapsed = time.perf_counter() - started
    predicted = estimator.predict(test_matrix)
    classifier_predictions[name] = predicted
    classifier_objects[name] = estimator
    row = metric_row(y_test, predicted, name)
    row.update({
        "negative_precision": precision_score(y_test, predicted, labels=["negative"], average="macro", zero_division=0),
        "positive_recall": recall_score(y_test, predicted, labels=["positive"], average="macro", zero_division=0),
        "training_seconds": elapsed,
    })
    classifier_results.append(row)

fit_and_record("BoW + Multinomial NB", X_train_bow, X_test_bow, MultinomialNB())
fit_and_record(
    "BoW + Logistic Regression", X_train_bow, X_test_bow,
    LogisticRegression(max_iter=1000, random_state=42),
)

tfidf_unigram = TfidfVectorizer()
X_train_tfidf_uni = tfidf_unigram.fit_transform(train_clean)
X_test_tfidf_uni = tfidf_unigram.transform(test_clean)
fit_and_record(
    "TF-IDF unigram + Logistic Regression", X_train_tfidf_uni, X_test_tfidf_uni,
    LogisticRegression(max_iter=1000, random_state=42),
)

tfidf_bigram = TfidfVectorizer(ngram_range=(1, 2))
X_train_tfidf_bi = tfidf_bigram.fit_transform(train_clean)
X_test_tfidf_bi = tfidf_bigram.transform(test_clean)
fit_and_record(
    "TF-IDF unigram/bigram + Logistic Regression", X_train_tfidf_bi, X_test_tfidf_bi,
    LogisticRegression(max_iter=1000, random_state=42),
)
fit_and_record(
    "TF-IDF unigram + balanced Logistic Regression",
    X_train_tfidf_uni, X_test_tfidf_uni,
    LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
)
fit_and_record(
    "Averaged CBoW + Logistic Regression",
    train_doc_vectors, test_doc_vectors,
    LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
)

results = pd.DataFrame(classifier_results).sort_values("macro_f1", ascending=False)
display(results.round(4))

comparison = pd.concat([
    rule_metrics.assign(
        negative_precision=[
            precision_score(y_test, heuristic_predictions, labels=["negative"], average="macro", zero_division=0),
            precision_score(y_test, vader_predictions, labels=["negative"], average="macro", zero_division=0),
        ],
        positive_recall=[
            recall_score(y_test, heuristic_predictions, labels=["positive"], average="macro", zero_division=0),
            recall_score(y_test, vader_predictions, labels=["positive"], average="macro", zero_division=0),
        ],
        training_seconds=np.nan,
    ),
    results,
], ignore_index=True)
print("Unified held-out comparison (macro-F1 is primary):")
display(comparison[[
    "approach", "accuracy", "macro_f1", "negative_precision", "positive_recall", "training_seconds",
]].sort_values("macro_f1", ascending=False).round(4))

fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=comparison.sort_values("macro_f1", ascending=False), x="macro_f1", y="approach", ax=ax)
ax.set_title("Held-out macro-F1 comparison")
ax.set_xlabel("Macro-F1")
fig.tight_layout()
plt.show()
"""
)

code(
    r"""
def text_pipeline(vectorizer, classifier):
    return Pipeline([("features", vectorizer), ("classifier", classifier)])

def clean_tfidf(ngram_range=(1, 1)):
    return TfidfVectorizer(
        preprocessor=clean_text, tokenizer=str.split, token_pattern=None,
        lowercase=False, ngram_range=ngram_range,
    )

cv_candidates = {
    "BoW + Multinomial NB": text_pipeline(
        CountVectorizer(preprocessor=clean_text, tokenizer=str.split, token_pattern=None, lowercase=False),
        MultinomialNB(),
    ),
    "BoW + Logistic Regression": text_pipeline(
        CountVectorizer(preprocessor=clean_text, tokenizer=str.split, token_pattern=None, lowercase=False),
        LogisticRegression(max_iter=1000, random_state=42),
    ),
    "TF-IDF unigram + Logistic Regression": text_pipeline(
        clean_tfidf(), LogisticRegression(max_iter=1000, random_state=42),
    ),
    "TF-IDF unigram/bigram + Logistic Regression": text_pipeline(
        clean_tfidf((1, 2)), LogisticRegression(max_iter=1000, random_state=42),
    ),
    "TF-IDF unigram + balanced Logistic Regression": text_pipeline(
        clean_tfidf(), LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
    ),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_rows = []
for name, pipeline in cv_candidates.items():
    started = time.perf_counter()
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv, scoring="f1_macro",
        n_jobs=1, return_train_score=False,
    )["test_score"]
    cv_rows.append({
        "approach": name,
        "fold_macro_f1": np.round(scores, 4).tolist(),
        "mean_cv_macro_f1": scores.mean(),
        "std_cv_macro_f1": scores.std(),
        "cv_seconds": time.perf_counter() - started,
    })
cv_results = pd.DataFrame(cv_rows).sort_values("mean_cv_macro_f1", ascending=False)
display(cv_results.round(4))
best_name = cv_results.iloc[0]["approach"]
print("Selected from training-only 5-fold CV:", best_name)

# Refit on the complete training split; do not use test results to select a model.
final_model = clone(cv_candidates[best_name]).fit(X_train, y_train)
final_predictions = final_model.predict(X_test)
print("Selected pipeline held-out metrics:")
display(pd.DataFrame([metric_row(y_test, final_predictions, best_name)]).round(4))
"""
)

code(
    r"""
model_errors = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": final_predictions,
})
model_errors = model_errors[model_errors["actual"] != model_errors["predicted"]]
print("Eight real misclassified test tweets:")
display(model_errors.head(8))
print("Error counts by actual and predicted class:")
display(pd.crosstab(model_errors["actual"], model_errors["predicted"], dropna=False))

import joblib
import json

final_model.training_sklearn_version = sklearn.__version__
model_path = ROOT / "sentiment_model.joblib"
joblib.dump(final_model, model_path)
reloaded_model = joblib.load(model_path)
assert set(reloaded_model.classes_) == set(LABEL_ORDER)
assert reloaded_model.predict([X_test.iloc[0]])[0] in LABEL_ORDER
reloaded_probabilities = reloaded_model.predict_proba([X_test.iloc[0]])[0]
assert np.isclose(reloaded_probabilities.sum(), 1.0)
assert reloaded_model.training_sklearn_version == sklearn.__version__
metadata = {
    "scikit_learn_version": sklearn.__version__,
    "selected_by": "mean five-fold stratified training macro-F1",
    "selected_pipeline": best_name,
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "random_state": RANDOM_STATE,
    "test_size": 0.2,
    "target_classes": LABEL_ORDER,
}
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "models" / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Saved and reloaded:", model_path, "| bytes:", model_path.stat().st_size)
print("Classes:", list(reloaded_model.classes_))
print("Prediction/probabilities:", reloaded_model.predict([X_test.iloc[0]]), reloaded_probabilities)
"""
)

markdown(
    """
## Task 7 - Part-of-Speech Tagging

**Objective:** Inspect grammatical tags and test whether POS-filtered features
change TF-IDF classification performance.

**Expected output:** Penn Treebank examples, real tweet tags, ambiguity examples,
the 2,000-tweet training POS distribution, adjective analysis, and measured F1.
"""
)

markdown(
    """
Penn Treebank tags describe grammatical roles (`NN` noun, `VB` verb, `JJ`
adjective, `RB` adverb). A rule-based tagger relies on patterns; a statistical
tagger uses learned context. Context matters: in "book a flight", *book* is a
verb, while "read the book" uses it as a noun. Likewise, *delayed* can be a
verb ("flight delayed") or adjective ("delayed flight").
"""
)

code(
    r"""
nltk.download("averaged_perceptron_tagger_eng", quiet=True)
tag_examples = data["text"].sample(n=5, random_state=42)
for text in tag_examples:
    print("Tweet:", text)
    print("Tags:", pos_tag_text(text))

for ambiguous in ("Please book a flight.", "I read the book.", "Flights delayed again.", "A delayed flight arrived."):
    print(ambiguous, "->", pos_tag_text(ambiguous))
"""
)

code(
    r"""
pos_counts = Counter()
for text in X_train.iloc[:2000]:
    pos_counts.update(tag for _, tag in pos_tag_text(text))
pos_distribution = pd.DataFrame(
    pos_counts.most_common(), columns=["Penn Treebank tag", "count"],
)
display(pos_distribution.head(20))
pos_distribution.head(20).sort_values("count").plot(
    kind="barh", x="Penn Treebank tag", y="count", legend=False, figsize=(9, 6),
)
plt.title("POS distribution in 2,000 training tweets")
plt.tight_layout()
plt.show()

adjective_counts = {"positive": Counter(), "negative": Counter()}
for text, label in zip(X_train, y_train):
    if label in adjective_counts:
        adjective_counts[label].update(
            word.lower() for word, tag in pos_tag_text(text) if tag.startswith("JJ")
        )
for label, counts in adjective_counts.items():
    print(f"Top 10 {label} adjectives:")
    display(pd.DataFrame(counts.most_common(10), columns=["adjective", "count"]))
"""
)

code(
    r"""
POS_FEATURE_TAGS = ("NN", "JJ", "VB", "RB")

def pos_filtered_text(text):
    return " ".join(
        word.lower() for word, tag in pos_tag_text(text)
        if tag.startswith(POS_FEATURE_TAGS)
    )

started = time.perf_counter()
train_pos_text = X_train.map(pos_filtered_text)
test_pos_text = X_test.map(pos_filtered_text)
pos_tfidf = TfidfVectorizer()
X_train_pos = pos_tfidf.fit_transform(train_pos_text)
X_test_pos = pos_tfidf.transform(test_pos_text)
pos_classifier = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
pos_classifier.fit(X_train_pos, y_train)
pos_predictions = pos_classifier.predict(X_test_pos)
pos_filtered_macro_f1 = f1_score(y_test, pos_predictions, average="macro")

full_text_classifier = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
full_text_classifier.fit(X_train_tfidf_uni, y_train)
full_text_macro_f1 = f1_score(y_test, full_text_classifier.predict(X_test_tfidf_uni), average="macro")
pos_comparison = pd.DataFrame([
    {"features": "Full-text TF-IDF", "macro_f1": full_text_macro_f1},
    {"features": "POS-filtered TF-IDF (NN/JJ/VB/RB)", "macro_f1": pos_filtered_macro_f1},
])
display(pos_comparison.round(4))
print(f"POS tagging and filtered classifier elapsed: {time.perf_counter() - started:.1f}s")
"""
)

markdown(
    """
## Final reproducibility notes

- The raw tweet text and target labels are used; airline is reserved for EDA.
- Duplicate tweet texts are removed before the 80/20 stratified split.
- Every learned vectorizer is fitted on training text; the test set is used only
  for the one-time comparison and final reporting.
- Both Word2Vec architectures are trained on the outer training tweets only.
- Five-fold stratified cross-validation uses only the outer training split and
  chooses the final classical text pipeline by mean macro-F1.
- The saved joblib pipeline includes its scikit-learn version attribute; the
  matching deployment version is pinned in `requirements.txt`.
"""
)

notebook = nbformat.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
)
nbformat.write(notebook, Path(__file__).parent / "notebooks" / "NLP_PR1.ipynb")
print(f"Created notebook with {len(cells)} cells.")
