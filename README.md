# Financial News NLP & Stock Price Direction Prediction

An academic quantitative finance and natural language processing (NLP) project exploring the relationship between financial news and Apple Inc. (AAPL) stock price movements.

The project combines a corpus of financial news articles with historical equity price data and evaluates whether text embeddings can capture information relevant to intraday price direction.

## Overview

| Component | Description |
|---|---|
| Financial asset | Apple Inc. (AAPL) |
| News corpus | Approximately 28,000 Apple-related financial news articles |
| NLP technique | Word2Vec (Skip-gram and CBOW) |
| Task | Binary classification of daily open-to-close price direction |
| Tools | Python, pandas, NumPy, NLTK, Gensim, scikit-learn |

## Methodology

1. **Data preprocessing:** Removed duplicate articles and missing content, filtered news associated with Apple, and applied tokenisation, stop-word removal and lemmatisation.
2. **Financial data integration:** Matched articles to historical AAPL opening and closing prices by publication date. Encoded price direction as 1 if the closing price was at least the opening price and 0 otherwise.
3. **Feature engineering:** Trained 100-dimensional Word2Vec embeddings using Skip-gram and CBOW, then represented each article by its average word embedding. Included article category as an additional feature.
4. **Classification:** Compared Logistic Regression, a Support Vector Machine, Gaussian Naive Bayes and a Decision Tree using the Skip-gram embeddings and article category.

## Results

The following accuracy values were recorded in the original notebook:

| Model | Recorded accuracy |
|---|---:|
| Support Vector Machine (polynomial kernel) | **55.55%** |
| Logistic Regression | 54.19% |
| Gaussian Naive Bayes | 52.31% |
| Decision Tree | 52.06% |

The SVM achieved the highest recorded accuracy, modestly exceeding the majority-class baseline of approximately 53.16% on its reported test set. These are exploratory results, not evidence of a profitable trading strategy. Some saved model outputs have different test-set sizes, so a consistent holdout would be required for a definitive comparison.

## Repository contents

The Jupyter notebook contains the implementation and the original saved outputs, allowing the methodology and results to be reviewed directly on GitHub.

The original news and stock-price datasets and intermediate vectorised CSV are not included. The notebook is shared as a snapshot of the academic project and has not been rerun or independently verified for end-to-end reproducibility.

## Further development

- Use chronological or walk-forward validation and fit text embeddings exclusively on training data.
- Align news publication timestamps with subsequent stock returns to reduce look-ahead bias.
- Compare Skip-gram and CBOW on a consistent evaluation set.
- Evaluate the economic significance of any out-of-sample predictive signal.

