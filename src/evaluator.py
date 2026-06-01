import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X_val, y_val, label_encoder, model_name='Model'):
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, average='macro')
    f1_per_class = f1_score(y_val, preds, average=None)

    print(f"\n{model_name} Evaluation:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Macro F1:  {f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_val, preds, target_names=label_encoder.classes_))

    return {
        'model_name': model_name,
        'accuracy': acc,
        'macro_f1': f1,
        'f1_per_class': f1_per_class,
        'predictions': preds
    }


def plot_confusion_matrix(y_true, y_pred, label_encoder, model_name='Model', save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax
    )
    ax.set_title(f'{model_name} Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name.lower().replace(" ", "_")}_confusion_matrix.png', dpi=150)
    plt.show()


def plot_all_confusion_matrices(models, X_val, y_val, label_encoder, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for ax, (name, model) in zip(axes, models.items()):
        preds = model.predict(X_val)
        cm = confusion_matrix(y_val, preds)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average='macro')
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            ax=ax
        )
        ax.set_title(f'{name}\nAcc: {acc:.4f} | Macro F1: {f1:.4f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

    plt.suptitle('All ML Models Confusion Matrix', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/all_confusion_matrices.png', dpi=150)
    plt.show()


def plot_per_class_f1(models, X_val, y_val, label_encoder, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    class_f1_results = {}

    for name, model in models.items():
        preds = model.predict(X_val)
        f1_per_class = f1_score(y_val, preds, average=None)
        class_f1_results[name] = f1_per_class

    class_f1_df = pd.DataFrame(class_f1_results, index=label_encoder.classes_)
    print("Per Class F1 Scores:")
    print(class_f1_df.round(4))

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(label_encoder.classes_))
    width = 0.2
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    for i, (name, color) in enumerate(zip(models.keys(), colors)):
        ax.bar(x + i * width, class_f1_df[name], width, label=name, color=color)

    ax.set_title('Per Class F1 Score Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Class')
    ax.set_ylabel('F1 Score')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(label_encoder.classes_)
    ax.legend()
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/per_class_f1_comparison.png', dpi=150)
    plt.show()


def plot_model_comparison(results, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    results_df = pd.DataFrame(results).T
    results_df['Accuracy'] = results_df['Accuracy'].astype(float)
    results_df['Macro F1'] = results_df['Macro F1'].astype(float)

    print("Models Comparison:")
    print(results_df[['Accuracy', 'Macro F1', 'Time']].sort_values('Macro F1', ascending=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    axes[0].bar(results_df.index, results_df['Accuracy'], color=colors)
    axes[0].set_title('Accuracy Comparison')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_ylim(0.5, 1.0)
    for i, v in enumerate(results_df['Accuracy']):
        axes[0].text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')

    axes[1].bar(results_df.index, results_df['Macro F1'], color=colors)
    axes[1].set_title('Macro F1 Comparison')
    axes[1].set_ylabel('Macro F1')
    axes[1].set_ylim(0.5, 1.0)
    for i, v in enumerate(results_df['Macro F1']):
        axes[1].text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')

    plt.suptitle('ML Baseline Models Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/ml_comparison.png', dpi=150)
    plt.show()


def error_analysis(val_df, y_val, preds, label_encoder, n_samples=5):
    val_df = val_df.copy()
    val_df['true_label'] = label_encoder.inverse_transform(y_val)
    val_df['predicted'] = label_encoder.inverse_transform(preds)

    errors = val_df[val_df['true_label'] != val_df['predicted']]
    correct = val_df[val_df['true_label'] == val_df['predicted']]

    print(f"Total samples:       {len(val_df)}")
    print(f"Correct predictions: {len(correct)}")
    print(f"Wrong predictions:   {len(errors)}")
    print(f"Error rate:          {len(errors)/len(val_df)*100:.2f}%")

    print(f"\nMost common misclassifications:")
    error_pairs = errors.groupby(['true_label', 'predicted']).size().sort_values(ascending=False).head(10)
    print(error_pairs)

    print(f"\nSample misclassified texts:")
    print("-" * 80)
    for _, row in errors.sample(n_samples, random_state=42).iterrows():
        print(f"True:      {row['true_label']}")
        print(f"Predicted: {row['predicted']}")
        print(f"Text:      {row['clean_text'][:200]}")
        print("-" * 80)