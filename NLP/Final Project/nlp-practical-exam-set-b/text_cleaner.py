
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.base import BaseEstimator, TransformerMixin


_NLTK_READY = False


def _ensure_nltk_resources():

    global _NLTK_READY

    if not _NLTK_READY:

        resources = [
            "punkt",
            "punkt_tab",
            "stopwords",
            "wordnet"
        ]

        for resource in resources:
            nltk.download(resource, quiet=True)

        _NLTK_READY = True


def clean_text(text):

    _ensure_nltk_resources()

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+", " ", text)

    # Remove mentions
    text = re.sub(r"@\w+", " ", text)

    # Keep hashtag words
    text = re.sub(r"#(\w+)", r"\1", text)

    # Keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization
    tokens = word_tokenize(text)

    # Keep important negation words
    stop_words = set(stopwords.words("english"))
    stop_words = stop_words - {"not", "no", "nor"}

    lemmatizer = WordNetLemmatizer()

    cleaned_tokens = []

    for token in tokens:

        if token not in stop_words and len(token) > 0:

            cleaned_tokens.append(
                lemmatizer.lemmatize(token)
            )

    return " ".join(cleaned_tokens)


class AverageWord2VecTransformer(
    BaseEstimator,
    TransformerMixin
):

    def __init__(self, word2vec_model, vector_size=100):

        self.word2vec_model = word2vec_model
        self.vector_size = vector_size


    def fit(self, X, y=None):

        return self


    def transform(self, X):

        feature_vectors = []

        for text in X:

            tokens = str(text).split()

            word_vectors = [
                self.word2vec_model.wv[word]
                for word in tokens
                if word in self.word2vec_model.wv
            ]

            if len(word_vectors) > 0:

                tweet_vector = np.mean(
                    word_vectors,
                    axis=0
                )

            else:

                tweet_vector = np.zeros(
                    self.vector_size,
                    dtype=np.float32
                )

            feature_vectors.append(tweet_vector)

        if len(feature_vectors) == 0:

            return np.empty(
                (0, self.vector_size),
                dtype=np.float32
            )

        return np.vstack(feature_vectors).astype(
            np.float32
        )
