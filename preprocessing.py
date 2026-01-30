"""
Data Preprocessing Module for Spam Email Detection

This module handles all data preprocessing steps including:
- Label mapping (ham → 0, spam → 1)
- Text cleaning (lowercase, punctuation removal, stopword removal)
- Feature extraction using Bag of Words and TF-IDF
- Train-test split
"""

import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

# Try to import NLTK stopwords, fallback to sklearn's English stopwords
try:
    import nltk
    from nltk.corpus import stopwords
    # Download stopwords if not already available
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))
except (ImportError, LookupError):
    # Fallback: Use sklearn's built-in English stopwords
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop_words = ENGLISH_STOP_WORDS


def load_data(file_path):
    """
    Load the spam email dataset from CSV file.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file containing the dataset
        
    Returns:
    --------
    pandas.DataFrame
        Loaded dataset with 'label' and 'message' columns
    """
    df = pd.read_csv(file_path)
    return df


def map_labels(df):
    """
    Map text labels to numerical values.
    ham → 0
    spam → 1
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'label' column containing 'ham' or 'spam'
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with mapped labels (0 or 1)
    """
    df = df.copy()
    
    # Check if 'label' column exists, try common variations
    if 'label' not in df.columns:
        # Try common column name variations (case-insensitive check)
        possible_label_cols = ['Category', 'category', 'Label', 'LABEL', 'labels', 'Labels', 'v1', 'type', 'Type']
        found_col = None
        for col in df.columns:
            if col.lower() in [x.lower() for x in possible_label_cols]:
                found_col = col
                break
        
        if found_col:
            df = df.rename(columns={found_col: 'label'})
            print(f"ℹ️  Renamed column '{found_col}' to 'label'")
        else:
            raise KeyError(
                f"Column 'label' not found! Available columns: {list(df.columns)}\n"
                f"Please ensure your CSV has a 'label' column (or rename one of the existing columns)."
            )
    
    # Check if label column has the expected values
    unique_labels = df['label'].unique()
    if not any(label in ['ham', 'spam'] for label in unique_labels):
        # Try case-insensitive matching
        df['label'] = df['label'].str.lower()
        unique_labels = df['label'].unique()
        if not any(label in ['ham', 'spam'] for label in unique_labels):
            raise ValueError(
                f"Label column should contain 'ham' or 'spam' values.\n"
                f"Found values: {list(unique_labels)}\n"
                f"Please check your dataset format."
            )
    
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df


def clean_text(text):
    """
    Clean text by converting to lowercase, removing punctuation and stopwords.
    
    Parameters:
    -----------
    text : str
        Raw text message
        
    Returns:
    --------
    str
        Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    # Join words back
    text = ' '.join(words)
    
    return text


def preprocess_data(df):
    """
    Preprocess the entire dataset by cleaning all messages.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'message' column
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with cleaned messages in 'cleaned_message' column
    """
    df = df.copy()
    
    # Check if 'message' column exists, try common variations
    if 'message' not in df.columns:
        # Try common column name variations (case-insensitive check)
        possible_message_cols = ['Message', 'MESSAGE', 'messages', 'Messages', 'v2', 'text', 'Text', 'content', 'Content']
        found_col = None
        for col in df.columns:
            if col.lower() in [x.lower() for x in possible_message_cols]:
                found_col = col
                break
        
        if found_col:
            df = df.rename(columns={found_col: 'message'})
            print(f"ℹ️  Renamed column '{found_col}' to 'message'")
        else:
            raise KeyError(
                f"Column 'message' not found! Available columns: {list(df.columns)}\n"
                f"Please ensure your CSV has a 'message' column (or rename one of the existing columns)."
            )
    
    df['cleaned_message'] = df['message'].apply(clean_text)
    return df


def extract_features_bow(text_data, max_features=5000):
    """
    Extract features using Bag of Words (CountVectorizer).
    
    Parameters:
    -----------
    text_data : array-like
        List or array of text messages
    max_features : int, default=5000
        Maximum number of features to extract
        
    Returns:
    --------
    tuple
        (vectorizer, feature_matrix)
        vectorizer: Fitted CountVectorizer object
        feature_matrix: Sparse matrix of features
    """
    vectorizer = CountVectorizer(max_features=max_features)
    feature_matrix = vectorizer.fit_transform(text_data)
    return vectorizer, feature_matrix


def extract_features_tfidf(text_data, max_features=5000):
    """
    Extract features using TF-IDF (TfidfVectorizer).
    
    Parameters:
    -----------
    text_data : array-like
        List or array of text messages
    max_features : int, default=5000
        Maximum number of features to extract
        
    Returns:
    --------
    tuple
        (vectorizer, feature_matrix)
        vectorizer: Fitted TfidfVectorizer object
        feature_matrix: Sparse matrix of features
    """
    vectorizer = TfidfVectorizer(max_features=max_features)
    feature_matrix = vectorizer.fit_transform(text_data)
    return vectorizer, feature_matrix


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into training and testing sets.
    
    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Target labels
    test_size : float, default=0.2
        Proportion of dataset to include in test split
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def prepare_data(file_path, feature_type='tfidf', max_features=5000, test_size=0.2):
    """
    Complete data preparation pipeline.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    feature_type : str, default='tfidf'
        Type of feature extraction: 'bow' or 'tfidf'
    max_features : int, default=5000
        Maximum number of features
    test_size : float, default=0.2
        Proportion of test data
        
    Returns:
    --------
    dict
        Dictionary containing:
        - 'X_train', 'X_test', 'y_train', 'y_test'
        - 'vectorizer': Fitted vectorizer object
        - 'feature_type': Type of features used
    """
    # Load data
    df = load_data(file_path)
    
    # Map labels
    df = map_labels(df)
    
    # Preprocess text
    df = preprocess_data(df)
    
    # Extract features
    if feature_type == 'bow':
        vectorizer, X = extract_features_bow(df['cleaned_message'], max_features)
    else:  # tfidf
        vectorizer, X = extract_features_tfidf(df['cleaned_message'], max_features)
    
    # Get labels
    y = df['label'].values
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'vectorizer': vectorizer,
        'feature_type': feature_type
    }

