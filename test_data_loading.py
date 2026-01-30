"""
Test Data Loading Script

This script demonstrates how to load and check your dataset using the preprocessing module.
"""

from preprocessing import load_data, map_labels, preprocess_data
import pandas as pd

def test_data_loading():
    """
    Test loading and preprocessing the dataset.
    """
    print("="*60)
    print("TESTING DATA LOADING")
    print("="*60)
    
    try:
        # Step 1: Load raw data
        print("\n[Step 1] Loading raw data from spam.csv...")
        df = load_data('spam.csv')
        print(f"✅ Loaded {len(df)} rows")
        print(f"   Columns: {list(df.columns)}")
        print(f"\n   First few rows:")
        print(df.head())
        
        # Step 2: Map labels
        print("\n[Step 2] Mapping labels (ham → 0, spam → 1)...")
        df_mapped = map_labels(df)
        print(f"✅ Labels mapped")
        print(f"   Label distribution:")
        print(df_mapped['label'].value_counts())
        print(f"\n   Sample labels: {df_mapped['label'].head().tolist()}")
        
        # Step 3: Preprocess text
        print("\n[Step 3] Preprocessing text (cleaning, stopwords removal)...")
        df_processed = preprocess_data(df_mapped)
        print(f"✅ Text preprocessed")
        print(f"\n   Original message sample:")
        print(f"   {df_processed['message'].iloc[0][:100]}...")
        print(f"\n   Cleaned message sample:")
        print(f"   {df_processed['cleaned_message'].iloc[0][:100]}...")
        
        # Step 4: Test feature extraction
        print("\n[Step 4] Testing feature extraction...")
        from preprocessing import extract_features_tfidf
        
        # Use a small sample for testing
        sample_texts = df_processed['cleaned_message'].head(100)
        vectorizer, features = extract_features_tfidf(sample_texts, max_features=100)
        
        print(f"✅ Features extracted")
        print(f"   Feature matrix shape: {features.shape}")
        print(f"   Number of features: {features.shape[1]}")
        
        print("\n" + "="*60)
        print("✅ All data loading tests passed!")
        print("="*60)
        print("\nYour dataset is ready to use with the main script.")
        print("Run: python main.py")
        
        return True
        
    except FileNotFoundError:
        print("\n❌ ERROR: spam.csv file not found!")
        print("\nTo get a dataset:")
        print("1. Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
        print("2. Or use any CSV file with 'label' and 'message' columns")
        print("3. Place it in this directory as 'spam.csv'")
        return False
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_data_loading()

