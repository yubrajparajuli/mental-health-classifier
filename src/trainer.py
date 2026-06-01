import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score


def build_tfidf(train_texts, max_features=50000, ngram_range=(1, 2)):
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = tfidf.fit_transform(train_texts)
    return tfidf, X_train


def get_models():
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        ),
        'Naive Bayes': MultinomialNB(),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        'SVM': LinearSVC(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ),
    }


def train_all_models(X_train, y_train, X_val, y_val, label_encoder):
    models = get_models()
    results = {}

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        elapsed = time.time() - start

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average='macro')
        results[name] = {
            'model': model,
            'Accuracy': acc,
            'Macro F1': f1,
            'Time': f'{elapsed:.1f}s'
        }

        print(f"\n{name}")
        print(f"  Accuracy: {acc:.4f} | Macro F1: {f1:.4f} | Time: {elapsed:.1f}s")

    return models, results


def get_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )
    return dict(zip(classes, weights))