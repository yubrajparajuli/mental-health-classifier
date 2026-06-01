import pickle
import os
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved: {path}")


def load_model(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_all_artifacts(models, tfidf, label_encoder, model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)

    # Save each model
    for name, model in models.items():
        filename = name.lower().replace(' ', '_')
        save_model(model, f'{model_dir}/{filename}.pkl')

    # Save tfidf and label encoder
    save_model(tfidf, f'{model_dir}/tfidf_vectorizer.pkl')
    save_model(label_encoder, f'{model_dir}/label_encoder.pkl')

    print("\nAll artifacts saved:")
    for f in os.listdir(model_dir):
        print(f"  models/{f}")


def load_all_artifacts(model_name='svm', model_dir='models'):
    model = load_model(f'{model_dir}/{model_name}.pkl')
    tfidf = load_model(f'{model_dir}/tfidf_vectorizer.pkl')
    label_encoder = load_model(f'{model_dir}/label_encoder.pkl')
    return model, tfidf, label_encoder


def get_model_info(model) -> dict:
    return {
        'model_type': type(model).__name__,
        'parameters': model.get_params()
    }