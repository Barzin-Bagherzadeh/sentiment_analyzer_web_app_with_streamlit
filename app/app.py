from pathlib import Path
import html
import re
import sys

import joblib
import pandas as pd
import streamlit as st

# Make the project root importable so the saved pipeline can find clean_text.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The custom preprocessing function must be importable before joblib loads the pipeline.
from src.preprocessing import clean_text


MODEL_PATH = PROJECT_ROOT / "sentiment_pipeline.joblib"


st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    """Load the Week 2 final pipeline once and cache it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Run the Week 2 notebook first to create sentiment_pipeline.joblib."
        )
    return joblib.load(MODEL_PATH)


def get_label(prediction):
    """Convert the model's numeric class into a readable sentiment label."""
    return "Positive" if int(prediction) == 1 else "Negative"


def get_confidence(pipeline, text):
    """Return the predicted label and its probability."""
    prediction = pipeline.predict([text])[0]

    if not hasattr(pipeline, "predict_proba"):
        raise AttributeError(
            "The saved model does not support predict_proba. "
            "Please check the final pipeline saved in Week 2."
        )

    probabilities = pipeline.predict_proba([text])[0]
    classes = list(pipeline.classes_)
    predicted_index = classes.index(prediction)
    confidence = float(probabilities[predicted_index])

    return get_label(prediction), confidence


def highlight_contributing_words(pipeline, review):
    """
    Optional explainability feature:
    use the TF-IDF Logistic Regression coefficients from the saved
    Week 2 pipeline to highlight words/ngrams that support each class.
    """
    try:
        vectorizer = pipeline.named_steps["tfidfvectorizer"]
        classifier = pipeline.named_steps["logisticregression"]
    except (AttributeError, KeyError):
        st.info(
            "Word highlighting is available when the saved pipeline "
            "contains a TF-IDF vectorizer and Logistic Regression model."
        )
        return

    if not hasattr(classifier, "coef_"):
        st.info("The selected model does not expose Logistic Regression coefficients.")
        return

    transformed = vectorizer.transform([review])
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    # Logistic Regression's coefficient direction is interpreted relative to
    # class 1. In this project, class 1 represents Positive sentiment.
    if list(classifier.classes_)[1] != 1:
        coefficients = -coefficients

    contributions = transformed.multiply(coefficients).toarray()[0]

    # Sum unigram and n-gram contributions for each word in the review.
    cleaned_words = clean_text(review).split()
    word_scores = {word: 0.0 for word in cleaned_words}

    for feature_index in transformed.nonzero()[1]:
        feature = feature_names[feature_index]
        contribution = float(contributions[feature_index])
        feature_words = feature.split()

        if not feature_words:
            continue

        width = len(feature_words)
        for start in range(len(cleaned_words) - width + 1):
            if cleaned_words[start:start + width] == feature_words:
                share = contribution / width
                for word in feature_words:
                    word_scores[word] = word_scores.get(word, 0.0) + share

    # Apply the calculated score to occurrences in the original review.
    # Repeated words use the same aggregate score.
    token_pattern = re.compile(r"\b[\w']+\b", flags=re.UNICODE)
    original_tokens = list(token_pattern.finditer(review))
    normalized_original = [clean_text(match.group()).strip() for match in original_tokens]

    highlighted = []
    cursor = 0

    for match, normalized_word in zip(original_tokens, normalized_original):
        highlighted.append(html.escape(review[cursor:match.start()]))

        score = word_scores.get(normalized_word, 0.0)
        token = html.escape(match.group())

        if score > 0:
            highlighted.append(
                f'<span style="background-color:#d1fae5;color:#065f46;'
                f'padding:2px 4px;border-radius:4px" title="Supports Positive">'
                f'{token}</span>'
            )
        elif score < 0:
            highlighted.append(
                f'<span style="background-color:#fee2e2;color:#991b1b;'
                f'padding:2px 4px;border-radius:4px" title="Supports Negative">'
                f'{token}</span>'
            )
        else:
            highlighted.append(token)

        cursor = match.end()

    highlighted.append(html.escape(review[cursor:]))

    st.markdown("**Word contribution highlighting**")
    st.markdown(
        "".join(highlighted),
        unsafe_allow_html=True
    )
    st.caption(
        "Green words support Positive sentiment; red words support Negative "
        "sentiment. This is an approximate explanation based on TF-IDF feature "
        "contributions, not a causal explanation."
    )


st.title("🎬 IMDB Movie Review Sentiment Analyzer")
st.write(
    "Analyze the sentiment of a single movie review or upload a CSV file "
    "to analyze multiple reviews using the final pipeline from Week 2."
)

try:
    pipeline = load_pipeline()
except Exception as error:
    st.error(f"Could not load the saved sentiment pipeline: {error}")
    st.stop()


single_tab, batch_tab = st.tabs(["Single Review", "Batch Analysis"])


with single_tab:
    st.subheader("Analyze a single review")
    review_text = st.text_area(
        "Enter a movie review:",
        height=180,
        placeholder="Write or paste your movie review here..."
    )

    analyze_button = st.button(
        "Analyze Review",
        type="primary",
        key="single_analyze"
    )

    if analyze_button:
        cleaned_input = review_text.strip()

        if not cleaned_input:
            st.warning("Please enter a review before clicking Analyze.")
        elif len(cleaned_input.split()) < 3:
            st.warning("Please enter a review containing at least 3 words.")
        else:
            try:
                sentiment, confidence = get_confidence(pipeline, cleaned_input)

                if sentiment == "Positive":
                    st.success(f"Predicted sentiment: {sentiment}")
                else:
                    st.error(f"Predicted sentiment: {sentiment}")

                st.metric("Confidence", f"{confidence:.2%}")
                st.progress(confidence)

                with st.expander("Why did the model make this prediction?"):
                    highlight_contributing_words(pipeline, cleaned_input)

            except Exception as error:
                st.error(f"An error occurred while analyzing the review: {error}")


with batch_tab:
    st.subheader("Analyze reviews from a CSV file")
    st.write("Upload a CSV file, then choose the column containing the reviews.")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="The file must be a CSV and should contain a column with review text."
    )

    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".csv"):
            st.error("Invalid file type. Please upload a .csv file.")
        elif uploaded_file.size == 0:
            st.error("The uploaded CSV file is empty.")
        else:
            try:
                uploaded_file.seek(0)
                data = pd.read_csv(uploaded_file)

                if data.empty:
                    st.error("The uploaded CSV contains no rows.")
                elif len(data.columns) == 0:
                    st.error("The uploaded CSV does not contain any columns.")
                else:
                    st.success(
                        f"CSV uploaded successfully: {len(data)} rows and "
                        f"{len(data.columns)} columns."
                    )

                    text_column = st.selectbox(
                        "Select the column containing review text:",
                        options=data.columns.tolist()
                    )

                    if st.button("Analyze CSV", type="primary", key="batch_analyze"):
                        results = data.copy()
                        review_series = results[text_column].fillna("").astype(str).str.strip()
                        valid_mask = review_series.ne("")

                        blank_count = int((~valid_mask).sum())
                        if blank_count:
                            st.warning(
                                f"{blank_count} blank row(s) were found. "
                                "They will be kept in the results without a prediction."
                            )

                        if not valid_mask.any():
                            st.error(
                                "No valid reviews were found. The selected text "
                                "column contains only blank values."
                            )
                        else:
                            valid_reviews = review_series[valid_mask].tolist()

                            try:
                                predictions = pipeline.predict(valid_reviews)

                                if not hasattr(pipeline, "predict_proba"):
                                    raise AttributeError(
                                        "The saved model does not support predict_proba."
                                    )

                                probabilities = pipeline.predict_proba(valid_reviews)
                                classes = list(pipeline.classes_)

                                labels = []
                                confidences = []

                                for prediction, probability_row in zip(
                                    predictions, probabilities
                                ):
                                    predicted_index = classes.index(prediction)
                                    labels.append(get_label(prediction))
                                    confidences.append(
                                        float(probability_row[predicted_index])
                                    )

                                results["Predicted Sentiment"] = None
                                results["Confidence"] = None

                                results.loc[valid_mask, "Predicted Sentiment"] = labels
                                results.loc[valid_mask, "Confidence"] = confidences

                                st.subheader("Prediction Results")
                                st.dataframe(results, use_container_width=True)

                                counts = (
                                    pd.Series(labels)
                                    .value_counts()
                                    .reindex(["Positive", "Negative"], fill_value=0)
                                )

                                positive_count = int(counts["Positive"])
                                negative_count = int(counts["Negative"])

                                col1, col2 = st.columns(2)
                                col1.metric("Positive reviews", positive_count)
                                col2.metric("Negative reviews", negative_count)

                                st.subheader("Sentiment Distribution")
                                chart_data = pd.DataFrame({
                                    "Sentiment": ["Positive", "Negative"],
                                    "Number of Reviews": [
                                        positive_count,
                                        negative_count
                                    ]
                                }).set_index("Sentiment")

                                st.bar_chart(chart_data)

                                csv_results = results.to_csv(index=False).encode("utf-8-sig")
                                st.download_button(
                                    label="Download Results",
                                    data=csv_results,
                                    file_name="sentiment_analysis_results.csv",
                                    mime="text/csv"
                                )

                            except Exception as error:
                                st.error(
                                    f"An error occurred while processing the CSV: {error}"
                                )

            except pd.errors.EmptyDataError:
                st.error("The uploaded CSV file is empty or has no readable data.")
            except UnicodeDecodeError:
                st.error(
                    "The file encoding could not be read. Please save the file "
                    "as a UTF-8 CSV and upload it again."
                )
            except pd.errors.ParserError:
                st.error(
                    "The CSV file format is invalid or damaged. Please check the file."
                )
            except Exception as error:
                st.error(f"Could not read the uploaded file: {error}")


st.divider()
st.caption(
    "Model: Week 2 saved sentiment pipeline | "
    "Classes: Negative (0) and Positive (1)"
)
