import streamlit as st 
from helper import predict_sentiment

st.title('Movie Review Sentiment Analizer')

text = st.text_input('Enter the movie review: ')

if st.button('Predict'):
    if text.strip():
        result = predict_sentiment(text)
        st.success(f"{result['label'].title()} Review")