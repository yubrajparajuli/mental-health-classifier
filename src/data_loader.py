import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessor import preprocess_text


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Drop Unique_ID column
    if 'Unique_ID' in df.columns:
        df = df.drop(columns=['Unique_ID'])

    # Drop duplicates
    df = df.drop_duplicates(subset='text')

    # Drop nulls
    df = df.dropna(subset=['text', 'status'])

    # Add helper columns
    df['word_count'] = df['text'].astype(str).apply(lambda x: len(x.split()))
    df['text_length'] = df['text'].astype(str).apply(len)

    # Remove very short texts
    df = df[df['word_count'] >= 3]

    # Remove extremely long texts above 99th percentile
    max_len = df['text_length'].quantile(0.99)
    df = df[df['text_length'] <= max_len]

    # Reset index
    df = df.reset_index(drop=True)

    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df['clean_text'] = df['text'].astype(str).apply(preprocess_text)
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    df['label'] = label_encoder.fit_transform(df['status'])

    train_df, val_df = train_test_split(
        df[['clean_text', 'status', 'label']],
        test_size=test_size,
        random_state=random_state,
        stratify=df['label']
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    return train_df, val_df, label_encoder