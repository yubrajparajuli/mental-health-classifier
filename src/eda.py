import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import re
import os


STOPWORDS = set([
    'i', 'me', 'my', 'the', 'a', 'an', 'and', 'or', 'but', 'in',
    'on', 'at', 'to', 'for', 'of', 'with', 'is', 'it', 'this',
    'that', 'was', 'are', 'be', 'as', 'so', 'do', 'if', 'not',
    'have', 'has', 'had', 'he', 'she', 'they', 'we', 'you', 'your',
    'his', 'her', 'their', 'our', 'its', 'been', 'will', 'would',
    'can', 'could', 'should', 'may', 'might', 'from', 'by', 'about',
    'just', 'get', 'got', 'like', 'up', 'out', 'there', 'what',
    'when', 'who', 'how', 'all', 'no', 'more', 'some', 'than',
    'then', 'them', 'these', 'those', 'into', 'also', 'only',
    'am', 've', 're', 'll', 't', 's', 'm', 'don', 'didn', 'doesn',
    'wasn', 'aren', 'won', 'can', 'one', 'now', 'know', 'want',
    'feel', 'think', 'really', 'even', 'still', 'much', 'going'
])


def plot_class_distribution(df, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    df['status'].value_counts().plot(
        kind='bar', ax=axes[0],
        color=['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    )
    axes[0].set_title('Class Distribution')
    axes[0].set_xlabel('Status')
    axes[0].set_ylabel('Count')
    axes[0].tick_params(axis='x', rotation=0)
    for p in axes[0].patches:
        axes[0].annotate(
            f'{int(p.get_height()):,}',
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='bottom', fontsize=11
        )

    df['status'].value_counts().plot(
        kind='pie', ax=axes[1], autopct='%1.1f%%', startangle=90
    )
    axes[1].set_title('Class Distribution %')
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/class_distribution.png', dpi=150)
    plt.show()


def plot_text_length_analysis(df, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for label in df['status'].unique():
        subset = df[df['status'] == label]['clean_text_length']
        axes[0, 0].hist(subset, bins=50, alpha=0.5, label=label)
    axes[0, 0].set_title('Text Length Distribution by Class')
    axes[0, 0].set_xlabel('Text Length (chars)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].legend()
    axes[0, 0].set_xlim(0, 3000)

    for label in df['status'].unique():
        subset = df[df['status'] == label]['clean_word_count']
        axes[0, 1].hist(subset, bins=50, alpha=0.5, label=label)
    axes[0, 1].set_title('Word Count Distribution by Class')
    axes[0, 1].set_xlabel('Word Count')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].legend()
    axes[0, 1].set_xlim(0, 600)

    mean_text = df.groupby('status')['clean_text_length'].mean().sort_values()
    axes[1, 0].barh(
        mean_text.index, mean_text.values,
        color=['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    )
    axes[1, 0].set_title('Mean Text Length per Class')
    axes[1, 0].set_xlabel('Mean Text Length (chars)')
    for i, v in enumerate(mean_text.values):
        axes[1, 0].text(v + 5, i, f'{v:.0f}', va='center')

    mean_words = df.groupby('status')['clean_word_count'].mean().sort_values()
    axes[1, 1].barh(
        mean_words.index, mean_words.values,
        color=['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    )
    axes[1, 1].set_title('Mean Word Count per Class')
    axes[1, 1].set_xlabel('Mean Word Count')
    for i, v in enumerate(mean_words.values):
        axes[1, 1].text(v + 0.5, i, f'{v:.0f}', va='center')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/text_length_analysis.png', dpi=150)
    plt.show()


def plot_wordcloud(df, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for i, label in enumerate(['Normal', 'Depression', 'Suicidal', 'Anxiety']):
        text = ' '.join(df[df['status'] == label]['clean_text'].astype(str).tolist())
        wc = WordCloud(
            width=800, height=400,
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(text)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f'{label}', fontsize=16, fontweight='bold')
        axes[i].axis('off')

    plt.suptitle('Word Cloud per Class', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/wordclouds.png', dpi=150)
    plt.show()


def plot_top_words(df, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, label in enumerate(['Normal', 'Depression', 'Suicidal', 'Anxiety']):
        text = ' '.join(df[df['status'] == label]['clean_text'].astype(str).tolist())
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        words = [w for w in words if w not in STOPWORDS]
        top_words = Counter(words).most_common(15)
        words_list, counts = zip(*top_words)

        axes[i].barh(
            words_list[::-1], counts[::-1],
            color=['#4C72B0', '#DD8452', '#55A868', '#C44E52'][i]
        )
        axes[i].set_title(f'Top 15 Words — {label}', fontsize=13, fontweight='bold')
        axes[i].set_xlabel('Frequency')
        for j, v in enumerate(counts[::-1]):
            axes[i].text(v + 10, j, str(v), va='center')

    plt.suptitle('Top 15 Most Frequent Words per Class', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/top_words_per_class.png', dpi=150)
    plt.show()


def plot_class_imbalance(df, save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    class_counts = df['status'].value_counts()
    imbalance_ratio = class_counts.max() / class_counts.min()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    bars = ax.bar(class_counts.index, class_counts.values, color=colors)
    ax.axhline(
        y=class_counts.mean(), color='red',
        linestyle='--', label=f'Mean: {class_counts.mean():.0f}'
    )
    ax.set_title(f'Class Imbalance (Ratio: {imbalance_ratio:.2f}x)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Status')
    ax.set_ylabel('Count')
    ax.legend()
    for bar, count in zip(bars, class_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2., bar.get_height() + 100,
            f'{count:,}', ha='center', va='bottom', fontweight='bold'
        )

    plt.tight_layout()
    plt.savefig(f'{save_dir}/class_imbalance.png', dpi=150)
    plt.show()


def run_eda(df, save_dir='outputs'):
    plot_class_distribution(df, save_dir)
    plot_text_length_analysis(df, save_dir)
    plot_wordcloud(df, save_dir)
    plot_top_words(df, save_dir)
    plot_class_imbalance(df, save_dir)