import gzip
import pickle
import string

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " " .join(y)


with open('vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with gzip.open('model.pkl.gz', 'rb') as f:
    model = pickle.load(f)

st.title("SMS Spam Classifier")
message = st.text_area("Enter a message")

if st.button("Check"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        vector = tfidf.transform([transform_text(message)]).toarray()
        if model.predict(vector)[0] == 1:
            st.error("Spam")
        else:
            st.success("Not spam")
