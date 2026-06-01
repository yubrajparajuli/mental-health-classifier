import pickle
from src.preprocessor import preprocess_text


def load_model(model_path: str):
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def load_artifacts(model_path: str, tfidf_path: str, encoder_path: str):
    model = load_model(model_path)
    tfidf = load_model(tfidf_path)
    label_encoder = load_model(encoder_path)
    return model, tfidf, label_encoder


def predict(text: str, model, tfidf, label_encoder) -> dict:
    clean = preprocess_text(text)
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]
    label = label_encoder.inverse_transform([pred])[0]

    # Get confidence scores if available
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(vec)[0]
        confidence = {
            label_encoder.inverse_transform([i])[0]: round(float(p), 4)
            for i, p in enumerate(proba)
        }
    else:
        # LinearSVC does not support predict_proba
        decision = model.decision_function(vec)[0]
        exp_scores = [float(2 ** s) for s in decision]
        total = sum(exp_scores)
        confidence = {
            label_encoder.inverse_transform([i])[0]: round(s / total, 4)
            for i, s in enumerate(exp_scores)
        }

    return {
        'text': text,
        'clean_text': clean,
        'prediction': label,
        'confidence': confidence
    }


def predict_batch(texts: list, model, tfidf, label_encoder) -> list:
    return [predict(text, model, tfidf, label_encoder) for text in texts]