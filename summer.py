import streamlit as st
import pickle
import re

# Clean function
def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Load model and vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Streamlit app
st.title("Fake News Detection App")
news = st.text_area("Enter news article content here")

if st.button("Predict"):
    if news:
        cleaned = clean(news)
        vectorized = vectorizer.transform([cleaned]).toarray()
        prediction = model.predict(vectorized)

        if prediction[0] == 0:
            st.success("This news article is predicted to be: *REAL* ✅")
        else:
            st.success("This news article is predicted to be: *FAKE* 🛑 *REAL* ✅")
    else:
        st.warning("Please enter some news text to predict.")
