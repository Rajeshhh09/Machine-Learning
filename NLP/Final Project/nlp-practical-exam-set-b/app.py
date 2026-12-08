import streamlit as st
import pandas as pd
import re
import joblib
import nltk

from pathlib import Path
from nltk import pos_tag
from nltk.tokenize import word_tokenize

# Import helper functions before loading the model
from text_cleaner import clean_text

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_pipeline.pkl"

# Page configuration
st.set_page_config(
    page_title="Airline Sentiment Analyzer",
    page_icon="✈️",
    layout="centered"
)

# Load trained pipeline
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Download POS resources when needed
@st.cache_resource
def load_pos_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)


try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# Sentiment labels
labels = {
    0: "Negative 😠",
    1: "Neutral 😐",
    2: "Positive 😊"
}

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("✈️ Airline Sentiment Analyzer")

st.sidebar.subheader("Example Tweets")

st.sidebar.markdown("**Negative 😠**")
st.sidebar.write("My flight was delayed and nobody helped me.")

st.sidebar.markdown("**Neutral 😐**")
st.sidebar.write("My flight is scheduled to depart at 6 PM.")

st.sidebar.markdown("**Positive 😊**")
st.sidebar.write("The crew was friendly and the service was excellent.")

st.sidebar.divider()

st.sidebar.subheader("About this Project")
st.sidebar.write(
    "This NLP project analyzes airline tweets and predicts "
    "whether passenger feedback is negative, neutral or positive."
)


# --------------------------------------------------
# Main Page
# --------------------------------------------------

st.title("✈️ Airline Tweet Sentiment Analyzer")

st.write(
    "Analyze airline customer feedback using Natural "
    "Language Processing and Machine Learning."
)

# Tweet input
tweet = st.text_area(
    "Enter your airline tweet:",
    height=130,
    placeholder="Paste your tweet here..."
)

# Analyse button
if st.button("Analyse Tweet", type="primary"):

    if not tweet.strip():

        st.warning("Please enter a tweet")

    else:

        # Clean the tweet
        cleaned_tweet = clean_text(tweet)

        # Predict sentiment
        prediction = int(
            model.predict([cleaned_tweet])[0]
        )

        # Predict class probabilities
        probabilities = model.predict_proba(
            [cleaned_tweet]
        )[0]

        # Display result
        st.subheader("Sentiment Prediction")

        if prediction == 0:
            st.error(labels[prediction])
            st.info("Suggested action: Route to customer care.")

        elif prediction == 1:
            st.warning(labels[prediction])
            st.info("Suggested action: Monitor customer feedback.")

        else:
            st.success(labels[prediction])
            st.info("Suggested action: Appreciate the customer feedback.")

        # Probability chart
        classifier_classes = (
            model.named_steps["classifier"].classes_
        )

        probability_df = pd.DataFrame({
            "Sentiment": [
                labels[int(class_id)]
                for class_id in classifier_classes
            ],
            "Probability": probabilities
        }).set_index("Sentiment")

        st.subheader("Sentiment Probability")

        st.bar_chart(probability_df)

        # Extract mentions and hashtags
        mentions = re.findall(r"@\w+", tweet)
        hashtags = re.findall(r"#\w+", tweet)

        st.subheader("Tweet Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Mentions**")
            st.write(mentions if mentions else "None found")

        with col2:
            st.write("**Hashtags**")
            st.write(hashtags if hashtags else "None found")

        # Optional POS tagging
        with st.expander("View POS Tags"):

            try:
                load_pos_resources()

                tokens = word_tokenize(tweet)
                tagged_words = pos_tag(tokens)

                pos_df = pd.DataFrame(
                    tagged_words,
                    columns=["Word", "POS Tag"]
                )

                st.dataframe(
                    pos_df,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as error:
                st.warning(f"POS tagging unavailable: {error}")
