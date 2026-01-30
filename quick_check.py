"""Quick CSV structure checker"""
import pandas as pd
import sys

try:
    df = pd.read_csv('spam.csv')
    print("="*60)
    print("CSV FILE STRUCTURE")
    print("="*60)
    print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumn names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. '{col}'")
    
    print(f"\nFirst 3 rows:")
    print(df.head(3).to_string())
    
    print(f"\n" + "="*60)
    print("CHECKING FOR REQUIRED COLUMNS")
    print("="*60)
    
    has_label = 'label' in df.columns or 'Label' in df.columns or 'v1' in df.columns
    has_message = 'message' in df.columns or 'Message' in df.columns or 'v2' in df.columns
    
    if has_label:
        label_col = 'label' if 'label' in df.columns else ('Label' if 'Label' in df.columns else 'v1')
        print(f"✓ Found label column: '{label_col}'")
        print(f"  Unique values: {df[label_col].unique()[:5]}")
    else:
        print("✗ Label column not found!")
        print("  Looking for: 'label', 'Label', or 'v1'")
    
    if has_message:
        msg_col = 'message' if 'message' in df.columns else ('Message' if 'Message' in df.columns else 'v2')
        print(f"✓ Found message column: '{msg_col}'")
    else:
        print("✗ Message column not found!")
        print("  Looking for: 'message', 'Message', or 'v2'")
    
    if not (has_label and has_message):
        print(f"\n⚠️  ISSUE DETECTED!")
        print(f"Your CSV has columns: {list(df.columns)}")
        print(f"But needs: 'label' and 'message'")
        print(f"\nSolution: Rename your columns or update the CSV file.")
    
except FileNotFoundError:
    print("✗ ERROR: spam.csv file not found!")
    sys.exit(1)
except Exception as e:
    print(f"✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

