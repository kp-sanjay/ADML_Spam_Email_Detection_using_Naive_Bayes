"""
Diagnostic script to check CSV file structure
"""
import pandas as pd
import os

file_path = 'spam.csv'

if not os.path.exists(file_path):
    print(f"❌ File '{file_path}' not found!")
else:
    print(f"✅ File '{file_path}' found!")
    try:
        df = pd.read_csv(file_path)
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nColumn names (with spaces/stripped):")
        for col in df.columns:
            print(f"  '{col}' (length: {len(col)})")
        
        print(f"\nFirst few rows:")
        print(df.head())
        
        print(f"\nColumn data types:")
        print(df.dtypes)
        
        # Check for common variations
        possible_label_cols = ['label', 'Label', 'LABEL', 'labels', 'Labels', 'type', 'Type', 'category', 'Category', 'v1']
        possible_message_cols = ['message', 'Message', 'MESSAGE', 'messages', 'Messages', 'text', 'Text', 'content', 'Content', 'v2']
        
        print(f"\n🔍 Looking for label column...")
        found_label = False
        for col in df.columns:
            if col.strip().lower() in [x.lower() for x in possible_label_cols]:
                print(f"  ✅ Found potential label column: '{col}'")
                print(f"     Unique values: {df[col].unique()[:10]}")
                found_label = True
        
        print(f"\n🔍 Looking for message column...")
        found_message = False
        for col in df.columns:
            if col.strip().lower() in [x.lower() for x in possible_message_cols]:
                print(f"  ✅ Found potential message column: '{col}'")
                found_message = True
        
        if not found_label or not found_message:
            print(f"\n⚠️  WARNING: Expected columns not found!")
            print(f"   Expected: 'label' and 'message'")
            print(f"   Found: {list(df.columns)}")
            
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        import traceback
        traceback.print_exc()

