"""Streamlit interface for the Airline Tweet Sentiment Analyzer."""

from pathlib import Path

import joblib
import streamlit as st

from nlp_utils import clean_text, heuristic_scores, pos_tag_text, vader_sentiment


MODEL_PATH = Path(__file__).with_name("sentiment_model.joblib")
EXAMPLES = {
    "Positive example": "Thanks @Delta for the friendly crew and a smooth flight!",
    "Negative example": "I am not happy with the long delay and lost luggage.",
    "Neutral example": "My flight from Boston to New York leaves at 6 pm.",
}
COLORS = {"positive": "#16803c", "neutral": "#a66b00", "negative": "#c62828"}


@st.cache_resource
def load_model():
    """Load the fitted scikit-learn pipeline once per Streamlit process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run the training notebook first."
        )
    return joblib.load(MODEL_PATH)


def set_example(text: str) -> None:
    st.session_state["tweet_input"] = text


def main() -> None:
    st.set_page_config(
        page_title="Airline Tweet Sentiment Analyzer",
        page_icon="✈️",
        layout="centered",
    )
    st.title("✈️ Airline Tweet Sentiment Analyzer")
    st.caption("From raw airline feedback to an interpretable sentiment prediction")

    with st.expander("About this project", expanded=True):
        st.write(
            "Explore how text cleaning, lexicon-based methods, VADER, and a "
            "classical TF-IDF machine-learning model can classify airline tweets."
        )
        st.markdown(
            "- **Dataset:** CrowdFlower US airline tweets, labeled negative, neutral, or positive.\n"
            "- **Model inputs:** Tweet text only; airline names are used for analysis, not prediction.\n"
            "- **Methods:** Heuristic lexicon, NLTK VADER, or the trained scikit-learn pipeline."
        )

    st.subheader("Try a tweet")
    button_columns = st.columns(3)
    for column, (label, text) in zip(button_columns, EXAMPLES.items()):
        column.button(
            label,
            key=f"example_{label}",
            on_click=set_example,
            args=(text,),
            use_container_width=True,
        )

    tweet = st.text_area(
        "Enter an airline tweet",
        key="tweet_input",
        height=130,
        placeholder="For example: The crew was helpful, but my flight was delayed.",
        max_chars=5000,
    )
    approach = st.selectbox(
        "Choose a prediction approach",
        ("Heuristic", "VADER", "Machine Learning"),
    )

    if len(tweet) > 500:
        st.warning("Input exceeds 500 characters; only the first 500 will be analyzed.")
    analyzed_tweet = tweet[:500]
    cleaned_tweet = clean_text(analyzed_tweet)

    if st.button("Predict sentiment", type="primary", use_container_width=True):
        if not analyzed_tweet.strip():
            st.warning("Enter a tweet or choose one of the examples before predicting.")
            return

        st.markdown("**Original tweet**")
        st.write(analyzed_tweet)
        st.markdown("**Cleaned tweet**")
        st.code(cleaned_tweet or "(no tokens remain after cleaning)", language=None)

        probabilities = None
        details = None
        try:
            if approach == "Heuristic":
                result = heuristic_scores(analyzed_tweet)
                sentiment = result["label"]
                details = (
                    f"Lexicon scores — positive: {result['positive_score']}, "
                    f"negative: {result['negative_score']}"
                )
            elif approach == "VADER":
                result = vader_sentiment(analyzed_tweet)
                sentiment = result["label"]
                details = f"VADER compound score: {result['compound']:.3f}"
            else:
                model = load_model()
                sentiment = str(model.predict([analyzed_tweet])[0])
                class_labels = list(model.classes_)
                probabilities = model.predict_proba([analyzed_tweet])[0]
                details = "Class probabilities are returned by the fitted model."
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except LookupError as error:
            st.error(
                "A required NLTK resource is missing. In the project environment, "
                "run `python -m nltk.downloader vader_lexicon` and try again."
            )
            st.caption(str(error))
            return
        except (ValueError, OSError, ImportError) as error:
            st.error(f"Could not produce a prediction: {error}")
            return

        st.markdown(
            f'<div style="padding:1rem;border-radius:.5rem;background:{COLORS[sentiment]}22;'
            f'border-left:6px solid {COLORS[sentiment]};font-size:1.2rem">'
            f'Predicted sentiment: <strong style="color:{COLORS[sentiment]}">'
            f'{sentiment.title()}</strong></div>',
            unsafe_allow_html=True,
        )
        if details:
            st.caption(details)

        if probabilities is not None:
            st.subheader("Model class probabilities")
            st.bar_chart(
                {label.title(): float(probability)
                 for label, probability in zip(class_labels, probabilities)},
                y_label="Probability",
            )
            st.caption(
                f"Model artifact: `{MODEL_PATH.name}` · "
                f"{len(class_labels)} trained classes"
            )

    with st.expander("Part-of-speech tags"):
        st.write(
            "POS tags identify grammatical roles such as nouns (NN), verbs (VB), "
            "adjectives (JJ), and adverbs (RB)."
        )
        if st.button("Tag the current tweet", key="tag_tweet"):
            if not analyzed_tweet.strip():
                st.info("Enter a tweet first.")
            else:
                try:
                    tags = pos_tag_text(analyzed_tweet)
                except LookupError as error:
                    st.error(
                        "The NLTK English POS tagger is missing. Run "
                        "`python -m nltk.downloader averaged_perceptron_tagger_eng`."
                    )
                    st.caption(str(error))
                except (ValueError, OSError, ImportError) as error:
                    st.error(f"Could not tag the tweet: {error}")
                else:
                    st.write(tags or "No word tokens to tag.")

    with st.expander("How to run locally"):
        st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")


if __name__ == "__main__":
    main()
