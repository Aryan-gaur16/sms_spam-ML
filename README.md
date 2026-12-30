# SMS Spam Classifier

A web app that predicts whether an SMS message is spam.

Live app: https://smsspam-ml-apvpbfm5zlexqbhjqpyakj.streamlit.app

## How it works
1. Cleans the text (lowercase, tokenise, remove stopwords, stemming)
2. Converts it to numbers with TF-IDF
3. Predicts with a soft voting model (SVC, Naive Bayes, Extra Trees)

## Results
- Accuracy: 97.8%
- Precision: 1.0

## Built with
Python, pandas, NLTK, scikit-learn, Streamlit
