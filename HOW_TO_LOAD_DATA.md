# How to Load and Check Your Dataset

This guide shows you exactly how to load and verify your spam email dataset.

## Quick Start

### Step 1: Check if your dataset exists and is valid

```bash
python check_dataset.py
```

This will show you:
- ✅ If the file exists
- ✅ Dataset shape (number of rows and columns)
- ✅ Column names
- ✅ Label distribution
- ✅ Sample messages
- ✅ Data quality (null values, etc.)

### Step 2: Test the data loading pipeline

```bash
python test_data_loading.py
```

This will test:
- ✅ Loading raw data
- ✅ Label mapping (ham → 0, spam → 1)
- ✅ Text preprocessing
- ✅ Feature extraction

## Manual Checking (Python)

### Option 1: Using the preprocessing module

```python
from preprocessing import load_data, map_labels, preprocess_data

# Load the dataset
df = load_data('spam.csv')

# Check basic info
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head())

# Check label distribution
print(f"\nLabel distribution:")
print(df['label'].value_counts())
```

### Option 2: Using pandas directly

```python
import pandas as pd

# Load dataset
df = pd.read_csv('spam.csv')

# Display basic information
print("Dataset Info:")
print(df.info())

print("\nDataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nLabel Distribution:")
print(df['label'].value_counts())

print("\nSample Messages:")
for idx, row in df.head(3).iterrows():
    print(f"\n[{row['label']}]")
    print(f"  {row['message'][:100]}...")
```

## Dataset Format Requirements

Your `spam.csv` file must have:

1. **Two columns:**
   - `label`: Contains 'ham' or 'spam'
   - `message`: Contains the email/text message

2. **Example format:**
   ```csv
   label,message
   ham,"Hi, how are you?"
   spam,"Congratulations! You've won $1000!"
   ham,"See you tomorrow"
   spam,"URGENT: Click here now!"
   ```

## Common Issues and Solutions

### Issue 1: File not found
```
❌ ERROR: File 'spam.csv' not found!
```
**Solution:** 
- Make sure `spam.csv` is in the same directory as your Python scripts
- Check the file name (case-sensitive: `spam.csv` not `Spam.csv`)

### Issue 2: Missing columns
```
❌ ERROR: Missing required columns: ['label', 'message']
```
**Solution:**
- Ensure your CSV has exactly these column names: `label` and `message`
- Check for typos or extra spaces in column names

### Issue 3: Wrong label format
```
⚠️  Warning: Labels should be 'ham' or 'spam'
```
**Solution:**
- Labels must be exactly 'ham' or 'spam' (lowercase)
- Check for typos, extra spaces, or different casing

### Issue 4: Empty file
```
❌ ERROR: File 'spam.csv' is empty!
```
**Solution:**
- Make sure your CSV file has data rows
- Check that the file is not corrupted

## Getting a Dataset

If you don't have a dataset yet:

1. **Download from Kaggle:**
   - Visit: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
   - Download the dataset
   - Rename to `spam.csv` and place in project directory

2. **Create a sample dataset:**
   ```python
   import pandas as pd
   
   sample_data = {
       'label': ['ham', 'spam', 'ham', 'spam', 'ham'],
       'message': [
           'Hi, how are you doing?',
           'Congratulations! You won $1000! Click here!',
           'Thanks for your email. I will reply soon.',
           'URGENT: Your account will be suspended!',
           'Meeting tomorrow at 3pm?'
       ]
   }
   
   df = pd.DataFrame(sample_data)
   df.to_csv('spam.csv', index=False)
   print("Sample dataset created!")
   ```

## Running the Full Pipeline

Once your dataset is verified:

```bash
python main.py
```

This will:
1. Load and preprocess your data
2. Train both models
3. Evaluate performance
4. Show comparison results
5. Allow you to test new emails

## Need Help?

If you encounter any issues:
1. Run `python check_dataset.py` to diagnose problems
2. Check the error messages carefully
3. Verify your CSV file format matches the requirements
4. Make sure all dependencies are installed: `pip install -r requirements.txt`

