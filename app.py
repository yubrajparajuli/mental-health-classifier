import streamlit as st
import pickle
from src.preprocessor import preprocess_text
from src.predictor import predict

st.set_page_config(
    page_title="Mental Health Classifier",
    page_icon="🧠",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    with open('models/pipeline/svm.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/pipeline/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('models/pipeline/label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    # Verify tfidf is fitted
    print(f"TF-IDF vocabulary size: {len(tfidf.vocabulary_)}")
    print(f"Model type: {type(model).__name__}")
    print(f"Classes: {label_encoder.classes_}")
    
    return model, tfidf, label_encoder

model, tfidf, label_encoder = load_artifacts()

COLORS = {
    'Normal':     '#2ecc71',
    'Depression': '#3498db',
    'Anxiety':    '#f39c12',
    'Suicidal':   '#e74c3c'
}

DESCRIPTIONS = {
    'Normal':     'The text does not show significant signs of mental health concerns.',
    'Depression': 'The text shows signs of depression such as hopelessness or sadness.',
    'Anxiety':    'The text shows signs of anxiety such as worry, fear or panic.',
    'Suicidal':   'The text shows signs of suicidal ideation. Please seek help immediately.'
}

st.title("🧠 Mental Health Text Classifier")
st.markdown("This app classifies text into one of four mental health categories: **Normal**, **Depression**, **Anxiety**, or **Suicidal**.")
st.warning("⚠️ This tool is for educational and research purposes only. It is not a clinical diagnosis tool.")

st.divider()

text_input = st.text_area(
    "Enter text to classify:",
    height=150,
    placeholder="Type or paste your text here..."
)

if st.button("Classify", type="primary", use_container_width=True):
    if not text_input.strip():
        st.error("Please enter some text.")
    else:
        result = predict(text_input, model, tfidf, label_encoder)
        prediction = result['prediction']
        confidence = result['confidence']
        color = COLORS[prediction]

        st.divider()
        st.markdown(f"### Prediction")
        st.markdown(
            f"<div style='background-color:{color};padding:20px;border-radius:10px;text-align:center;'>"
            f"<h2 style='color:white;margin:0;'>{prediction}</h2>"
            f"</div>",
            unsafe_allow_html=True
        )

        st.markdown(f"\n**{DESCRIPTIONS[prediction]}**")

        st.markdown("### Confidence Scores")
        for label, score in sorted(confidence.items(), key=lambda x: x[1], reverse=True):
            st.markdown(f"**{label}**")
            st.progress(score, text=f"{score*100:.1f}%")

        if prediction == 'Suicidal':
            st.error("🚨 If you or someone you know is in crisis, please contact a mental health professional or call a crisis helpline immediately.")

st.divider()
st.markdown(
    "<div style='text-align:center;color:gray;font-size:12px;'>"
    "Built for educational purposes only. Not for clinical use."
    "</div>",
    unsafe_allow_html=True
)