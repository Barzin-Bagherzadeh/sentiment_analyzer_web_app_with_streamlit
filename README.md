# IMDB Movie Review Sentiment Analysis

A machine learning project focused on **IMDB movie review sentiment analysis** using Natural Language Processing (NLP) and Scikit-learn.

The project is developed in three stages:

- **Week 1 – Initial Sentiment Analysis:** Building a baseline sentiment classifier using Bag-of-Words features and Logistic Regression.
- **Week 2 – Better Features and Honest Evaluation:** Improving feature extraction using TF-IDF and word pairs, comparing classification models, tuning hyperparameters, and evaluating performance using multiple metrics.
- **Week 3 – Sentiment Analyzer Web App:** Developing an interactive web application using Streamlit to analyze individual movie reviews and perform batch sentiment analysis on CSV files.

The project demonstrates the complete workflow of a traditional machine learning classification task, from data exploration and preprocessing to model training, evaluation, deployment, and interactive predictions.

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Week 1: Initial Sentiment Analysis](#week-1-initial-sentiment-analysis)
- [Week 2: Better Features and Honest Evaluation](#week-2-better-features-and-honest-evaluation)
- [Week 3: Sentiment Analyzer Web App](#week-3-sentiment-analyzer-web-app)
- [Technologies and Libraries](#technologies-and-libraries)
- [Model Evaluation](#model-evaluation)
- [Feature Analysis](#feature-analysis)
- [Error Analysis](#error-analysis)
- [Saving and Loading the Pipeline](#saving-and-loading-the-pipeline)
- [Making Predictions](#making-predictions)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License and Dataset Attribution](#license-and-dataset-attribution)

## Overview

Sentiment analysis is a Natural Language Processing (NLP) task that aims to identify the emotional tone or opinion expressed in a piece of text.

In this project, machine learning models are developed to classify IMDB movie reviews as either **positive** or **negative**.

The project follows a practical text classification workflow, including:

- Data loading and exploration
- Text preprocessing
- Label encoding
- Train-test splitting
- Feature extraction
- Model training
- Model evaluation
- Error analysis
- Hyperparameter optimization
- Pipeline saving and loading
- Making predictions on new text
- Developing an interactive web application

The project is organized into three stages.

**Week 1 – Initial Sentiment Analysis**

A baseline Logistic Regression model is developed using `CountVectorizer`. A second experiment investigates the effect of removing English stop words.

**Week 2 – Better Features and Honest Evaluation**

The baseline approach is improved and evaluated using TF-IDF, word pairs (bigrams), Logistic Regression, and Multinomial Naive Bayes. Additional evaluation metrics, hyperparameter optimization, and feature analysis are introduced to gain a better understanding of model performance.

**Week 3 – Sentiment Analyzer Web App**

The final machine learning pipeline from Week 2 is integrated into a Streamlit application. The application allows users to analyze individual movie reviews and upload CSV files for batch sentiment prediction.

## Project Objectives

The main objectives of this project are to:

- Explore and analyze a real-world movie review dataset.
- Examine the distribution of positive and negative reviews.
- Implement a custom text-cleaning function.
- Convert textual data into numerical representations.
- Build a baseline sentiment classification model.
- Investigate the effect of English stop-word removal.
- Improve feature extraction using TF-IDF.
- Experiment with unigrams and bigrams.
- Compare Logistic Regression and Multinomial Naive Bayes.
- Evaluate models using Accuracy, Precision, Recall, and F1 Score.
- Visualize classification results using a confusion matrix.
- Identify words that contribute to positive and negative predictions.
- Analyze incorrectly classified reviews.
- Optimize model parameters using GridSearchCV.
- Save and reload a complete machine learning pipeline.
- Make predictions directly from raw text.
- Develop an interactive sentiment analysis application using Streamlit.
- Perform individual and batch sentiment predictions.
- Validate user input and handle common file-related errors.
- Visualize batch prediction results and allow users to download them.

## Dataset

This project uses the **IMDB Dataset of 50K Movie Reviews**, available on Kaggle.

The dataset contains 50,000 movie reviews, each associated with a sentiment label.

| Property | Description |
|---|---|
| Dataset | IMDB Dataset of 50K Movie Reviews |
| Number of reviews | 50,000 |
| Text column | `review` |
| Target column | `sentiment` |
| Sentiment classes | Positive and Negative |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |

The dataset is balanced, with an equal number of positive and negative reviews.

**Dataset source:** [IMDB Dataset of 50K Movie Reviews on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

After downloading the dataset, place the CSV file in the following directory:

`data/raw/IMDB Dataset.csv`

## Project Workflow

The project is divided into three main stages.

# Week 1: Initial Sentiment Analysis

The first stage focuses on building a basic sentiment classification model and understanding the main steps of text classification.

### 1. Data Loading and Exploration

The dataset is loaded into a Pandas DataFrame using `pd.read_csv()`.

The initial exploration includes:

- Displaying the first three complete movie reviews.
- Examining the sentiment distribution using `value_counts()`.
- Calculating the number of words in each review.
- Visualizing review-length distribution using a histogram.

The analysis confirms that the dataset contains 25,000 positive and 25,000 negative reviews.

### 2. Text Preprocessing

A custom function named `clean_text()` is implemented to perform basic text cleaning.

The function applies the following operations:

1. Converts all characters to lowercase.
2. Removes HTML tags using regular expressions.
3. Removes punctuation using Python's `string` module.
4. Replaces consecutive whitespace characters with a single space.
5. Removes leading and trailing whitespace.

The function is applied to all 50,000 reviews to create cleaned text for model training.

### 3. Label Encoding

The original sentiment labels are categorical strings:

- `positive`
- `negative`

They are converted into numerical values:

| Original Label | Encoded Value |
|---|---:|
| Positive | 1 |
| Negative | 0 |

### 4. Train-Test Split

The dataset is divided into training and testing subsets using `train_test_split()`.

| Parameter | Value |
|---|---|
| Test size | 20% |
| Training size | 80% |
| Random state | 42 |

This produces:

- 40,000 training reviews.
- 10,000 testing reviews.

### 5. Text Vectorization

`CountVectorizer` from Scikit-learn is used to convert cleaned reviews into numerical representations.

The vectorizer is configured with:

`CountVectorizer(max_features=10000)`

The vectorizer is fitted only on the training data. The test data is transformed using the already-fitted vectorizer to prevent data leakage.

### 6. Model Training

A Logistic Regression classifier is trained using:

`LogisticRegression(max_iter=1000)`

### 7. Model Evaluation

The model is evaluated using test accuracy.

**Test Accuracy: 87.93%**

### 8. Stop Words Experiment

A second experiment investigates whether removing common English stop words improves classification performance.

The second vectorizer is configured with:

`CountVectorizer(max_features=10000, stop_words='english')`

Both models are evaluated on the same test set.

| Experiment | Test Accuracy |
|---|---:|
| Without stop-word removal | 87.93% |
| With stop-word removal | 87.09% |

Removing English stop words reduces accuracy by **0.84 percentage points**.

This suggests that some commonly occurring English words may contain useful information for sentiment classification.

### 9. Prediction on New Texts

Both models are tested using five manually selected example sentences.

Both models correctly classify four examples but incorrectly classify:

`Not bad at all.`

Although this sentence generally expresses positive sentiment, both models predict a negative sentiment.

This highlights a limitation of basic Bag-of-Words representations when dealing with negation and contextual meaning.

# Week 2: Better Features and Honest Evaluation

The second stage focuses on improving feature extraction, comparing classification algorithms, and evaluating model performance more comprehensively.

### 1. Consistent Train-Test Split

To ensure a fair comparison with Week 1, the same train-test split configuration is used:

| Parameter | Value |
|---|---|
| Test size | 20% |
| Training size | 80% |
| Random state | 42 |

The same dataset and split are used for all experiments.

### 2. TF-IDF Feature Extraction

Instead of relying only on raw word frequencies, the second stage introduces `TfidfVectorizer`.

TF-IDF (Term Frequency-Inverse Document Frequency) assigns weights to words based on their frequency in a review and their distribution across the dataset.

This helps reduce the influence of words that appear frequently across many documents.

The vectorizer is integrated into a Scikit-learn Pipeline together with the classifier.

A custom `clean_text()` function is used as the vectorizer's preprocessor, allowing raw text to be passed directly into the pipeline.

### 3. Unigrams and Bigrams

Three model configurations are compared:

| Model | Feature Extraction | Classifier |
|---|---|---|
| Model 1 | TF-IDF Unigrams | Logistic Regression |
| Model 2 | TF-IDF Unigrams + Bigrams | Logistic Regression |
| Model 3 | TF-IDF Unigrams + Bigrams | Multinomial Naive Bayes |

**Unigrams** represent individual words, such as:

- `good`
- `movie`
- `amazing`

**Bigrams** represent consecutive pairs of words, such as:

- `not good`
- `very bad`
- `highly recommended`

Including bigrams allows the model to consider some word-order information and recognize expressions that may be difficult to interpret using individual words alone.

### 4. Model Comparison

The three configurations are trained and evaluated using the same training and testing sets.

The evaluation includes:

- Accuracy
- F1 Score

F1 Score is used as the primary metric for selecting the best model, while Accuracy is also considered when comparing performance.

**Week 2 Model Results**

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Week 1 Baseline | 87.93% | 0.880837 |
| TF-IDF + Logistic Regression (Unigrams) | 90.30% | 0.904809 |
| TF-IDF + Logistic Regression (Unigrams + Bigrams) | 90.25% | 0.904309 |
| TF-IDF + Multinomial Naive Bayes | 89.02% | 0.888073 |
| Tuned Logistic Regression | **90.38%** | **0.905334** |

The TF-IDF Logistic Regression model using unigrams performs slightly better than the bigram configuration among the three initial variations. The tuned Logistic Regression model achieves the highest test Accuracy and F1 Score overall.

### 5. Classification Report

The final tuned Logistic Regression model is evaluated further using `classification_report()`.

The report includes:

- **Precision:** Of the reviews predicted as positive, Precision measures how many are actually positive. It indicates how reliable the model's positive predictions are.
- **Recall:** Recall measures how many of all actual positive reviews the model correctly identifies.
- **F1 Score:** The harmonic mean of Precision and Recall.

These metrics provide a more detailed understanding of model performance than accuracy alone.

### 6. Confusion Matrix

A confusion matrix is generated for the best-performing initial model (TF-IDF Logistic Regression with unigrams).

It shows:

- True Positives
- True Negatives
- False Positives
- False Negatives

This visualization helps identify the types of classification errors made by the model.

### 7. Hyperparameter Optimization (Optional)

GridSearchCV is used as an additional experiment to investigate whether tuning model parameters can improve performance.

The search focuses on two parameters:

**Logistic Regression – C**

Controls the strength of regularization.

**TF-IDF – min_df**

Specifies the minimum number of documents in which a term must appear to be included in the vocabulary.

The parameter search uses:

```python
param_grid = {
    "tfidfvectorizer__min_df": [1, 2],
    "logisticregression__C": [0.1, 1, 10]
}
```

Three-fold cross-validation is used to evaluate different parameter combinations.

The search is performed using only the training data. The test set remains reserved for final evaluation.

The best parameters found by GridSearchCV are:

| Parameter | Best Value |
|---|---:|
| `logisticregression__C` | 10 |
| `tfidfvectorizer__min_df` | 2 |

The best mean cross-validation F1 Score is **0.89711476**.

The optimized model is then evaluated on the same test set and compared with the original models. It achieves **90.38% Accuracy** and an **F1 Score of 0.905334**.

### 8. Final Model Selection

The final pipeline is selected by comparing the F1 Scores of the three main models and the tuned Logistic Regression model.

The tuned Logistic Regression model is selected as the final model because it achieves the highest test F1 Score among the evaluated configurations.

The selected model is then used for feature analysis, saving, and prediction.

# Week 3: Sentiment Analyzer Web App

The third stage focuses on turning the final machine learning pipeline developed in Week 2 into an interactive web application using Streamlit.

Instead of requiring users to run notebook cells or write Python code, the application provides a simple interface for analyzing movie reviews.

The application uses the saved `sentiment_pipeline.joblib` file, which contains the final tuned Logistic Regression pipeline from Week 2.

### 1. Loading the Trained Pipeline

The application loads the saved machine learning pipeline using Joblib.

A function decorated with `@st.cache_resource` is used to load the model.

This allows the trained pipeline to be loaded once and reused during the application session instead of being loaded again for every prediction.

The application also makes the project's custom preprocessing function available when loading the saved pipeline.

### 2. Single Review Analysis

The first part of the application allows users to analyze one movie review at a time.

The interface includes:

- A text area for entering a movie review.
- An Analyze button to start the prediction.
- The predicted sentiment label.
- A confidence score representing the model's estimated probability for the predicted class.

The model returns one of two sentiment labels:

- **Positive**
- **Negative**

The application uses `predict()` to obtain the predicted class and `predict_proba()` to obtain the probability estimates.

The confidence score is displayed as a percentage.

The result is also presented using a colored result area to make positive and negative predictions easier to distinguish.

### 3. Input Validation

The application validates the user's input before making a prediction.

The following conditions are checked:

- Empty or whitespace-only input.
- Reviews containing fewer than three words.

If the input does not meet the minimum requirements, the application displays an appropriate warning instead of attempting to classify it.

### 4. Batch Sentiment Analysis

The second part of the application allows users to analyze multiple reviews from a CSV file.

Users can upload a CSV file containing movie reviews and select the column that contains the text to be analyzed.

The application uses a dropdown menu to let users choose the appropriate text column.

After selecting the column, the application processes the valid reviews and generates predictions.

The resulting table includes the original data together with the prediction results and confidence scores.

### 5. File Validation and Error Handling

The application includes basic validation and error handling for uploaded CSV files.

It handles common situations such as:

- Uploading a file with an unsupported format.
- Uploading an empty CSV file.
- Uploading a CSV file that cannot be decoded or parsed.
- Selecting a column that does not contain usable review text.
- Rows containing empty or whitespace-only reviews.

Appropriate error or warning messages are displayed to help users understand the problem.

Empty review rows are not passed to the model for prediction.

### 6. Prediction Summary and Visualization

After batch analysis, the application displays a summary of the prediction results.

The summary includes the number of positive and negative predictions.

A bar chart is used to visualize the distribution of predicted sentiments.

This provides a quick overview of the overall sentiment distribution in the uploaded reviews.

### 7. Downloading Prediction Results

Users can download the batch prediction results as a CSV file.

The downloaded file contains the original data together with the generated sentiment labels and confidence scores.

This allows users to save, review, and use the prediction results outside the Streamlit application.

### 8. Feature Contribution Explanation

As an additional feature, the application includes an explanation of words that contribute to a prediction.

The explanation uses the TF-IDF features and Logistic Regression coefficients from the trained model.

Words contributing toward a positive prediction are highlighted in green, while words contributing toward a negative prediction are highlighted in red.

This provides a simple way to explore which words in a review are associated with the model's prediction.

These highlighted contributions are approximate model-based explanations. They should not be interpreted as proof that an individual word independently determines the sentiment of a review.

## Technologies and Libraries

The project is implemented in Python using the following libraries:

| Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Regular Expressions (`re`) | HTML tag removal and text processing |
| String | Punctuation removal |
| Scikit-learn | Feature extraction, model training, pipelines, and evaluation |
| Joblib | Saving and loading trained pipelines |
| Streamlit | Building the interactive web application |

### Main Scikit-learn Components

**Week 1:**

- `train_test_split`
- `CountVectorizer`
- `LogisticRegression`
- `accuracy_score`

**Week 2:**

- `TfidfVectorizer`
- `MultinomialNB`
- `make_pipeline`
- `classification_report`
- `confusion_matrix`
- `accuracy_score`
- `f1_score`
- `GridSearchCV`

**Week 3:**

- The saved Scikit-learn pipeline
- `predict()`
- `predict_proba()`

## Model Evaluation

Model evaluation is performed in two stages during the model development process.

### Week 1 Evaluation

The baseline Logistic Regression model uses CountVectorizer without stop-word removal.

| Metric | Result |
|---|---:|
| Test Accuracy | 87.93% |

The second experiment removes English stop words and achieves 87.09% accuracy.

### Week 2 Evaluation

The second stage evaluates three different model configurations and performs additional hyperparameter optimization.

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Week 1 Baseline | 87.93% | 0.880837 |
| TF-IDF + Logistic Regression (Unigrams) | 90.30% | 0.904809 |
| TF-IDF + Logistic Regression (Unigrams + Bigrams) | 90.25% | 0.904309 |
| TF-IDF + Multinomial Naive Bayes | 89.02% | 0.888073 |
| Tuned Logistic Regression | **90.38%** | **0.905334** |

The tuned Logistic Regression model achieves the best overall results, improving on the Week 1 baseline by **2.45 percentage points in Accuracy**.

Precision and Recall are also examined through the classification report to provide a more balanced view of the model's performance.

### Week 3 Application

Week 3 focuses on using the trained model in an interactive application rather than training a new classifier.

The Streamlit application uses the final Week 2 pipeline for both single-review and batch predictions.

The confidence score displayed by the application is based on the probability returned by `predict_proba()`.

## Feature Analysis

To better understand how Logistic Regression makes predictions, the second stage examines the model's learned coefficients.

The 15 most influential positive and 15 most influential negative features are extracted.

- Features with larger positive coefficients contribute more strongly toward positive predictions.
- Features with more negative coefficients contribute more strongly toward negative predictions.

A horizontal bar chart is used to visualize these features.

This analysis helps identify which words and word pairs are associated with each sentiment class.

The coefficient analysis is performed using the TF-IDF Logistic Regression model with unigrams. This is the best-performing Logistic Regression model among the three initial configurations and provides the coefficients used for the displayed feature analysis.

The most influential positive features include:

`great`, `excellent`, `best`, `wonderful`, `perfect`, `amazing`, `710`, `brilliant`, `loved`, `enjoyed`, `favorite`, `highly`, `fun`, `today`, and `love`.

The most influential negative features include:

`worst`, `bad`, `waste`, `awful`, `boring`, `poor`, `terrible`, `nothing`, `worse`, `dull`, `horrible`, `poorly`, `minutes`, `unfortunately`, and `fails`.

These features are generally consistent with the sentiment labels they help predict.

## Error Analysis

The second stage also examines five incorrectly classified reviews from the test set.

The purpose is to understand why some reviews are difficult for the model to classify.

Potential patterns include:

- **Negation:** Expressions such as `not good`.
- **Sarcasm:** Words used in an ironic or unexpected way.
- **Mixed Opinions:** Reviews containing both positive and negative statements.
- **Context:** Expressions whose meaning depends on surrounding words.

It seems that some reviews contain words with meanings opposite to the overall sentiment of the text, which may mislead the model and cause incorrect predictions. This could be one of the reasons why the model failed to correctly classify these five reviews.

This analysis provides insight into the limitations of traditional machine learning approaches for understanding natural language.

## Saving and Loading the Pipeline

The final selected model is saved using Joblib.

The complete pipeline includes:

1. Text preprocessing.
2. TF-IDF feature extraction.
3. The trained classification model.

The pipeline is saved as:

`sentiment_pipeline.joblib`

Because preprocessing and feature extraction are included in the pipeline, raw text can be passed directly to the model without manually cleaning or vectorizing the input.

The saved pipeline is also loaded again to verify that it produces predictions after reloading.

The custom `clean_text()` function is maintained in `src/preprocessing.py` so that it remains importable when loading the saved pipeline.

The same saved pipeline is used by the Streamlit application in Week 3.

## Making Predictions

The final pipeline can classify new English movie reviews.

The prediction process consists of the following steps:

1. Pass raw text to the loaded pipeline.
2. Apply the custom text-cleaning function.
3. Convert the cleaned text into TF-IDF features.
4. Predict the sentiment using the trained classifier.

The model returns one of two labels:

- `1`: Positive
- `0`: Negative

Unlike the initial Week 1 implementation, the complete Week 2 pipeline handles preprocessing and feature extraction automatically.

In Week 3, the same pipeline is used inside the Streamlit application to make predictions through a graphical user interface.

For individual reviews, the application displays the predicted sentiment and confidence score.

For CSV files, the application generates predictions for valid review rows and allows users to download the results.

## Project Structure

```text
IMDB Movie Review Sentiment Analysis/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── IMDB Dataset.csv
│
├── notebooks/
│   ├── imdb_sentiment_analysis.ipynb
│   ├── better_features_and_honest_evaluation.ipynb
│   └── test_pipleline.ipynb
│
├── src/
│   └── preprocessing.py
│
├── sentiment_pipeline.joblib
├── .gitignore
├── README.md
└── requirements.txt
```

**Folder and File Description:**

- `app/`: Contains the Streamlit application developed in Week 3.
- `app/app.py`: The main application file for individual and batch sentiment analysis.
- `data/raw/`: Contains the original IMDB dataset.
- `notebooks/`: Contains the Jupyter notebooks for the three project stages.
- `imdb_sentiment_analysis.ipynb`: The notebook for Week 1 baseline sentiment analysis.
- `better_features_and_honest_evaluation.ipynb`: The notebook for Week 2 feature improvement, model comparison, and evaluation.
- `test_pipleline.ipynb`: The notebook used for testing the machine learning pipeline.
- `src/`: Contains reusable preprocessing functions.
- `src/preprocessing.py`: Contains the custom `clean_text()` function.
- `sentiment_pipeline.joblib`: Stores the final trained machine learning pipeline from Week 2.
- `.gitignore`: Specifies files and folders that should not be tracked by Git.
- `requirements.txt`: Lists the required Python libraries.

## Installation and Usage

Follow these steps to install the project and run the Streamlit application.

### 1. Clone the Repository

```bash
git clone https://github.com/Barzin-Bagherzadeh/sentiment_analyzer_web_app_with_streamlit.git
```

### 2. Navigate to the Project Directory

```bash
cd sentiment_analyzer_web_app_with_streamlit
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

From the root directory of the project, run:

```bash
python -m streamlit run app/app.py
```

The application will open in your default web browser.

### 7. Analyze a Single Movie Review

1. Open the **Single Review** section of the application.
2. Enter an English movie review into the text area.
3. Click the Analyze button.
4. View the predicted sentiment and confidence score.

### 8. Analyze Multiple Reviews

1. Open the **Batch Analysis** section.
2. Upload a CSV file containing movie reviews.
3. Select the column that contains the review text.
4. Run the batch analysis.
5. Review the prediction table and sentiment distribution chart.
6. Download the results as a CSV file.

**Note:** The application requires the saved `sentiment_pipeline.joblib` file and the project's preprocessing module to be available in their expected locations.

## Key Findings

The experiments across the first two weeks produced several important findings:

- **TF-IDF improved performance:** The TF-IDF Logistic Regression model with unigrams achieved 90.30% accuracy, compared with 87.93% for the Week 1 Bag-of-Words baseline.
- **Unigrams performed slightly better than bigrams:** Adding bigrams did not improve performance in this experiment. The unigram model achieved 90.30% accuracy, while the unigram + bigram model achieved 90.25%.
- **Logistic Regression outperformed Multinomial Naive Bayes:** The TF-IDF Logistic Regression model achieved better accuracy and F1-score than Multinomial Naive Bayes.
- **Hyperparameter tuning provided a small improvement:** GridSearchCV identified the best parameters as `C=10` and `min_df=2`. The tuned Logistic Regression model achieved 90.38% accuracy and an F1-score of 0.905334.
- **Feature analysis provided useful insights:** The model assigned positive and negative coefficients to words that were generally consistent with their sentiment.
- **Error analysis highlighted language complexity:** Negation, sarcasm, mixed opinions, and context can make sentiment classification difficult.
- **The final pipeline can be reused:** Saving preprocessing, feature extraction, and the classifier together makes it possible to use the trained model on new raw text without repeating the training process.
- **The model can be used through a web interface:** Week 3 integrates the final pipeline into a Streamlit application for individual and batch sentiment analysis.

Overall, the experiments show that improving feature extraction and tuning model parameters can lead to better sentiment classification performance. The final stage also demonstrates how a trained machine learning model can be integrated into an interactive application.

## Limitations

Despite achieving good performance, the project has several limitations:

- **Context Understanding:** Traditional machine learning models do not fully understand the context or deeper meaning of sentences.
- **Sarcasm and Irony:** The model may struggle with sarcastic or ironic reviews.
- **Negation:** Expressions such as `not bad` can sometimes lead to incorrect predictions.
- **Domain Dependency:** The model is trained on movie reviews and may not perform as well on text from other domains.
- **Feature Limitations:** TF-IDF represents text using word frequencies and does not fully capture semantic relationships between words.
- **Confidence Interpretation:** The probability returned by the classifier is an estimate and should not automatically be interpreted as a guarantee that a prediction is correct.
- **Application Input:** The model is designed for English movie reviews. Its predictions may be less reliable for very short, non-English, or unrelated text.

## Future Improvements

Possible future improvements include:

- Experimenting with additional text preprocessing techniques.
- Exploring other machine learning algorithms.
- Testing different n-gram ranges and TF-IDF configurations.
- Using word embeddings to capture semantic relationships.
- Exploring deep learning models such as LSTM or BERT.
- Testing the Streamlit application with a wider range of user-provided reviews.
- Improving the model's ability to handle negation, sarcasm, and context.
- Improving the visual presentation of prediction explanations.
- Adding more detailed statistics and visualizations to batch analysis.

## License and Dataset Attribution

This project was developed for educational purposes as part of a machine learning and natural language processing learning project.

The dataset used in this project is the IMDB Dataset of 50K Movie Reviews, containing 50,000 movie reviews labeled as positive or negative.

Dataset source:

[IMDB Dataset of 50K Movie Reviews – Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Please refer to the dataset source for its usage terms and licensing information.