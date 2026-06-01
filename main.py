import os
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_data, clean_data, preprocess_data, split_data
from src.eda import run_eda
from src.trainer import build_tfidf, train_all_models
from src.evaluator import (
    plot_all_confusion_matrices,
    plot_per_class_f1,
    plot_model_comparison,
    error_analysis
)
from src.model import save_all_artifacts
from src.predictor import predict


def main():
    # Paths
    DATA_PATH = 'data/raw/mental_heath_unbanlanced.csv'
    MODEL_DIR = 'models/pipeline'
    OUTPUT_DIR = 'outputs/pipeline'
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Load data
    print("=" * 50)
    print("Step 1: Loading Data")
    print("=" * 50)
    df = load_data(DATA_PATH)
    print(f"Loaded: {df.shape}")

    # Step 2: Clean data
    print("\n" + "=" * 50)
    print("Step 2: Cleaning Data")
    print("=" * 50)
    df = clean_data(df)
    print(f"After cleaning: {df.shape}")

    # Step 3: Preprocess text
    print("\n" + "=" * 50)
    print("Step 3: Preprocessing Text")
    print("=" * 50)
    df = preprocess_data(df)
    df['clean_text_length'] = df['clean_text'].astype(str).apply(len)
    df['clean_word_count'] = df['clean_text'].astype(str).apply(lambda x: len(x.split()))
    print("Text preprocessing done")

    # Save cleaned data
    df.to_csv('data/processed/mental_health_cleaned.csv', index=False)
    print("Cleaned data saved to data/processed/mental_health_cleaned.csv")

    # Step 4: EDA
    print("\n" + "=" * 50)
    print("Step 4: EDA & Visualizations")
    print("=" * 50)
    run_eda(df, save_dir=OUTPUT_DIR)

    # Step 5: Split data
    print("\n" + "=" * 50)
    print("Step 5: Splitting Data")
    print("=" * 50)
    train_df, val_df, label_encoder = split_data(df)
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")
    print(f"Label mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

    # Step 6: TF-IDF
    print("\n" + "=" * 50)
    print("Step 6: TF-IDF Vectorization")
    print("=" * 50)
    tfidf, X_train = build_tfidf(train_df['clean_text'])
    X_val = tfidf.transform(val_df['clean_text'])
    y_train = train_df['label']
    y_val = val_df['label']
    print(f"TF-IDF matrix shape: {X_train.shape}")

    # Step 7: Train models
    print("\n" + "=" * 50)
    print("Step 7: Training ML Models")
    print("=" * 50)
    models, results = train_all_models(X_train, y_train, X_val, y_val, label_encoder)

    # Step 8: Evaluate
    print("\n" + "=" * 50)
    print("Step 8: Evaluation")
    print("=" * 50)
    plot_model_comparison(
        {k: {'Accuracy': v['Accuracy'], 'Macro F1': v['Macro F1'], 'Time': v['Time']}
         for k, v in results.items()},
        save_dir=OUTPUT_DIR
    )
    plot_all_confusion_matrices(models, X_val, y_val, label_encoder, save_dir=OUTPUT_DIR)
    plot_per_class_f1(models, X_val, y_val, label_encoder, save_dir=OUTPUT_DIR)

    # Step 9: Error analysis on best model
    print("\n" + "=" * 50)
    print("Step 9: Error Analysis")
    print("=" * 50)
    best_preds = models['SVM'].predict(X_val)
    error_analysis(val_df, y_val.values, best_preds, label_encoder)

    # Step 10: Save artifacts
    print("\n" + "=" * 50)
    print("Step 10: Saving Artifacts")
    print("=" * 50)
    save_all_artifacts(models, tfidf, label_encoder, model_dir=MODEL_DIR)

    # Step 11: Test prediction
    print("\n" + "=" * 50)
    print("Step 11: Sample Predictions")
    print("=" * 50)
    test_texts = [
        "I feel great today, life is wonderful",
        "I can't stop crying, everything feels hopeless",
        "I don't want to live anymore",
        "My heart is racing, I can't breathe, so anxious"
    ]
    svm_model = models['SVM']
    for text in test_texts:
        result = predict(text, svm_model, tfidf, label_encoder)
        print(f"Text:       {text}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']}")
        print("-" * 50)


if __name__ == '__main__':
    main()