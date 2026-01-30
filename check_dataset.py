"""
Dataset Checking Script

This script helps you verify that your spam.csv dataset is properly formatted
and can be loaded correctly.
"""

import pandas as pd
import os

def check_dataset(file_path='spam.csv'):
    """
    Check if the dataset exists and is properly formatted.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    """
    print("="*60)
    print("DATASET CHECKER")
    print("="*60)
    
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"\n❌ ERROR: File '{file_path}' not found!")
        print(f"   Current directory: {os.getcwd()}")
        print(f"\n   Please ensure '{file_path}' is in the project directory.")
        return False
    
    print(f"\n✅ File '{file_path}' found!")
    
    try:
        # Try to load the dataset
        print(f"\n📂 Loading dataset...")
        df = pd.read_csv(file_path)
        
        print(f"✅ Dataset loaded successfully!")
        
        # Check basic info
        print(f"\n{'='*60}")
        print("DATASET INFORMATION")
        print(f"{'='*60}")
        print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\nColumn names: {list(df.columns)}")
        
        # Check required columns
        required_columns = ['label', 'message']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"\n❌ ERROR: Missing required columns: {missing_columns}")
            print(f"   Required columns: {required_columns}")
            print(f"   Available columns: {list(df.columns)}")
            return False
        
        print(f"\n✅ All required columns present!")
        
        # Check for null values
        print(f"\n{'='*60}")
        print("DATA QUALITY CHECK")
        print(f"{'='*60}")
        null_counts = df.isnull().sum()
        if null_counts.sum() > 0:
            print("⚠️  Warning: Found null values:")
            for col, count in null_counts.items():
                if count > 0:
                    print(f"   {col}: {count} null values")
        else:
            print("✅ No null values found!")
        
        # Check label distribution
        print(f"\n{'='*60}")
        print("LABEL DISTRIBUTION")
        print(f"{'='*60}")
        if 'label' in df.columns:
            label_counts = df['label'].value_counts()
            print(label_counts)
            print(f"\nTotal: {len(df)} emails")
            
            # Check if labels are in expected format
            unique_labels = df['label'].unique()
            print(f"\nUnique labels: {list(unique_labels)}")
            
            expected_labels = ['ham', 'spam']
            if all(label in expected_labels for label in unique_labels):
                print("✅ Labels are in correct format (ham/spam)")
            else:
                print(f"⚠️  Warning: Labels should be 'ham' or 'spam'")
                print(f"   Found: {list(unique_labels)}")
        
        # Display sample data
        print(f"\n{'='*60}")
        print("SAMPLE DATA (First 5 rows)")
        print(f"{'='*60}")
        print(df.head().to_string())
        
        # Display sample messages
        print(f"\n{'='*60}")
        print("SAMPLE MESSAGES")
        print(f"{'='*60}")
        for idx, row in df.head(3).iterrows():
            print(f"\n[{row['label'].upper()}]")
            message_preview = str(row['message'])[:100]
            if len(str(row['message'])) > 100:
                message_preview += "..."
            print(f"  {message_preview}")
        
        print(f"\n{'='*60}")
        print("✅ Dataset check completed successfully!")
        print(f"{'='*60}\n")
        
        return True
        
    except pd.errors.EmptyDataError:
        print(f"\n❌ ERROR: File '{file_path}' is empty!")
        return False
    except pd.errors.ParserError as e:
        print(f"\n❌ ERROR: Could not parse CSV file!")
        print(f"   Error: {str(e)}")
        return False
    except Exception as e:
        print(f"\n❌ ERROR: An error occurred while loading the dataset!")
        print(f"   Error type: {type(e).__name__}")
        print(f"   Error message: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = check_dataset('spam.csv')
    
    if success:
        print("\n✅ Your dataset is ready to use!")
        print("   You can now run: python main.py")
    else:
        print("\n❌ Please fix the issues above before running the main script.")
        print("\nDataset requirements:")
        print("  - File name: spam.csv")
        print("  - Required columns: 'label', 'message'")
        print("  - Labels should be: 'ham' or 'spam'")
        print("  - No empty file")

