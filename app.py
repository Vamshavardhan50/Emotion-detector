import streamlit as st
import joblib
import string
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Load NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

# Load model and vectorizer
try:
    model = joblib.load("logistic_model.pkl")  # or logistic_model_joblib.pkl if needed
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
except Exception as e:
    st.error(f"Error loading model/vectorizer: {e}")
    st.stop()

# Emotion mappings
emotion_labels = {
    "happy": "😊 Happy",
    "sad": "😢 Sad",
    "anger": "😠 Angry",
    "fear": "😨 Fear",
    "surprise": "😲 Surprised",
    "disgust": "🤢 Disgusted",
    "neutral": "😐 Neutral"
}

emotion_explanation = {
    "happy": "This text expresses joy, satisfaction, or excitement.",
    "sad": "The tone here reflects sorrow, disappointment, or grief.",
    "anger": "The sentence contains strong negative emotions or frustration.",
    "fear": "The language suggests anxiety, nervousness, or caution.",
    "surprise": "The message seems unexpected or astonishing.",
    "disgust": "The text contains aversion or distaste.",
    "neutral": "The tone appears emotionally neutral or objective."
}

emotion_gifs = {
    "happy": "https://media.giphy.com/media/OkJat1YNdoD3W/giphy.gif",
    "sad": "https://media.giphy.com/media/3o6Zt481isNVuQI1l6/giphy.gif",
    "anger": "https://media.giphy.com/media/l3vR85PnGsBwu1PFK/giphy.gif",
    "fear": "https://media.giphy.com/media/j2ajOpHNlT4re/giphy.gif",
    "surprise": "https://media.giphy.com/media/1xVcz6GJrL7gI/giphy.gif",
    "disgust": "https://media.giphy.com/media/5xaOcLGvzHxDKjufnLW/giphy.gif",
    "neutral": "https://media.giphy.com/media/xUPGcgtKxm3qFJmwTC/giphy.gif"
}

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([i for i in text if not i.isdigit()])
    text = ''.join([i for i in text if i.isascii()])
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered = [word for word in tokens if word not in stop_words]
    return ' '.join(filtered)

# Streamlit UI
st.set_page_config(page_title="Emotion Classifier", page_icon="💬")
st.title("💬 Emotion Detector")
st.write("Type any sentence and find out what emotion it expresses!")

user_input = st.text_area("📝 Enter your sentence here:")

if st.button("🔍 Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        try:
            cleaned = clean_text(user_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]
            proba = model.predict_proba(vectorized)[0]

            # Display prediction
            emoji_label = emotion_labels.get(prediction, prediction)
            explanation = emotion_explanation.get(prediction, "No explanation available.")
            gif = emotion_gifs.get(prediction)

            st.markdown(f"### 🎯 **Predicted Emotion:** <span style='color: green;'>{emoji_label}</span>", unsafe_allow_html=True)
            st.info(f"💡 {explanation}")

            if gif:
                st.image(gif, width=200)

            # Confidence bar chart
            st.write("### 📊 Confidence Scores")
            proba_df = pd.DataFrame({
                "Emotion": model.classes_,
                "Confidence": proba
            }).sort_values(by="Confidence", ascending=False)
            st.bar_chart(proba_df.set_index("Emotion"))

        except Exception as e:
            st.error(f"Error during prediction: {e}")
