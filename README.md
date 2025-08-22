# Sentiment Analysis of Worldlink App Reviews

This project performs sentiment analysis on reviews web scraped from the Worldlink app using Python, pandas, scikit-learn, and natural language processing (NLP) techniques. The goal is to classify reviews as positive or negative based on their ratings and analyze key patterns in the data.

## Project Overview

The script processes a dataset of Worldlink app reviews, preprocesses the text, performs exploratory data analysis (EDA), and trains a Support Vector Machine (SVM) classifier to predict sentiment. Visualizations such as word clouds, review length distributions, and performance metrics (e.g., confusion matrix, ROC curve) are generated to provide insights into the data and model performance.

## Requirements

To run the script, install the following Python packages:

```bash
pip install pandas scikit-learn matplotlib seaborn nltk wordcloud joblib numpy
```

Additionally, download required NLTK data within the script:

```python
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Dataset

The dataset (`worldlinkapp_reviews2.csv`) should contain the following columns:
- `Reviews`: Text of the reviews.
- `rating`: Numerical rating (1-5).
- `date`: Date of the review.
- Optional columns: `title`, `likes`, `id`, `response`, `avatar`, `iso_date`.

The dataset is loaded using pandas and preprocessed for analysis.

## Preprocessing Steps

1. **Column Removal**: Removes unnecessary columns (`title`, `likes`, `id`, `response`, `avatar`, `iso_date`, `date`, `cleaned_reviews`, `reviews_length`, `Reviews`) if they exist.
2. **Text Cleaning**:
   - Removes punctuation.
   - Converts text to lowercase.
   - Removes extra whitespace.
3. **Text Preprocessing**:
   - Tokenizes text using NLTK's `word_tokenize`.
   - Removes stopwords.
   - Applies lemmatization using `WordNetLemmatizer`.
4. **Feature Extraction**: Uses `TfidfVectorizer` to convert preprocessed text into numerical features for model training.

## Exploratory Data Analysis (EDA)

The script generates several visualizations to explore the dataset:

1. **Review Count Over Time**: A line plot showing the number of reviews per month, with the peak review date highlighted.
2. **Rating Distribution**: A bar plot of rating counts on the date with the most reviews.
3. **Review Length Distribution**: A histogram of review lengths (in characters).
4. **Word Clouds**:
   - Word cloud for all reviews.
   - Separate word clouds for negative (ratings 1-3) and positive (ratings 4-5) reviews.
5. **Top Words**: Lists the top 10 most frequent words in preprocessed reviews to highlight key themes.

## Sentiment Analysis

- **Sentiment Labeling**: Reviews are labeled as:
  - `Negative` for ratings 1-2.
  - `Positive` for ratings 3-5.
- **Model Training**:
  - Uses a linear SVM classifier (`SVC(kernel='linear')`) to predict sentiment.
  - The dataset is split into 80% training and 20% testing sets.
  - Text is vectorized using `TfidfVectorizer` with parameters: `min_df=5`, `max_df=0.8`, `sublinear_tf=True`, `use_idf=True`.
- **Model Evaluation**:
  - Prints training and prediction times.
  - Outputs a classification report with precision, recall, and F1-score for positive and negative classes.
  - Displays a confusion matrix heatmap.
  - Plots a Receiver Operating Characteristic (ROC) curve with the Area Under the Curve (AUC).

## Model Saving

The trained SVM model and TF-IDF vectorizer are saved for reuse:

```python
joblib.dump(classifier_linear, 'svm_model_linear.joblib')
joblib.dump(vectorizer, 'Vectorizer.joblib')
```

## Sentiment Prediction Function

A function `predict_sentiment(text)` is provided to predict the sentiment of new text input:

```python
def predict_sentiment(text):
    preprocessed_text = preprocess_text(text)
    features = vectorizer.transform([preprocessed_text])
    prediction = classifier_linear.predict(features)[0]
    return prediction
```

## Usage

1. Ensure the dataset (`worldlinkapp_reviews2.csv`) is in the correct directory or update the file path in the script.
2. Install dependencies and run the notebook. 


## Output

- **Console Output**:
  - Total number of non-empty responses.
  - Sample of reviews.
  - Removed columns and DataFrame previews.
  - Summary statistics.
  - Top 10 frequent words.
  - Model performance metrics (classification report, training/prediction times).
- **Visualizations**:
  - Line plot of review counts over time.
  - Bar plot of rating distribution.
  - Histogram of review lengths.
  - Word clouds for all, negative, and positive reviews.
  - Confusion matrix heatmap.
  - ROC curve with AUC.

## Notes

- The script assumes the dataset is in CSV format and contains the required columns (`Reviews`, `rating`, `date`).
- If columns are missing, warnings are printed, and the script adapts to the available columns.
- The sentiment labeling threshold can be adjusted in the `sentiment_label` function if needed.
- For large datasets, consider optimizing the `TfidfVectorizer` parameters or using a different classifier.

## Future Improvements

- Experiment with other classifiers (e.g., Random Forest, Logistic Regression).
- Fine-tune `TfidfVectorizer` parameters for better feature extraction.
- Add cross-validation to improve model robustness.
- Incorporate additional features (e.g., review length, sentiment intensity).