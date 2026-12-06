# Indonesian Political Tweet Sentiment

Classifying Indonesian-language political tweets as positive, neutral or negative, comparing text representations and classifiers.

## Data
1,815 labelled tweets in Bahasa Indonesia, balanced across classes (612 positive, 607 neutral, 596 negative). 80/20 train/test split (363 test tweets).

## Pipeline
1. Indonesian stopword removal, punctuation and special-character cleanup, normalisation and stemming, tokenisation
2. EDA: most frequent words overall and per sentiment, words unique to each sentiment (bar charts, treemaps)
3. Modelling: 3 representations x 3 classifiers, plus an LSTM

## Results (test accuracy)
| Representation | Random Forest | SVM | Decision Tree |
|---|---|---|---|
| Count Vectorizer | 60.3% | 61.2% | 46.3% |
| TF-IDF | 58.4% | **62.3%** | 42.4% |
| Word2Vec CBOW | 28.4% | 41.1% | 31.7% |
| Word2Vec Skip-gram | 40.5% | 39.9% | 32.5% |

LSTM (Keras embedding + LSTM): 32.5%, i.e. it did not learn beyond chance.

## Takeaways
- Simple frequency features (TF-IDF + SVM) beat averaged Word2Vec trained on this small corpus
- 1,815 tweets is too little to train word embeddings or an LSTM from scratch; a pretrained Indonesian model (e.g. IndoBERT) is the obvious next step
- The LSTM label encoding (-1/0/1 passed to one-hot) should be fixed to 0/1/2 before re-running

## Stack
Python, pandas, scikit-learn, gensim, TensorFlow/Keras, seaborn, plotly
