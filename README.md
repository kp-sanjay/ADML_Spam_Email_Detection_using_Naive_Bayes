# Spam Email Detection using Naive Bayes

A complete end-to-end Machine Learning project for detecting spam emails using Naive Bayes classification algorithms.

## Project Overview

This project implements a spam email detection system using two variants of Naive Bayes:
- **Multinomial Naive Bayes**: Optimized for discrete text features (word counts, TF-IDF)
- **Gaussian Naive Bayes**: Works with continuous features (converted from sparse matrices)

## Problem Statement

Spam emails continue to be a major problem in email communication. While spam filters exist, many of them fail to effectively detect new or more sophisticated spam emails. This project aims to build an efficient spam detection system using machine learning models to classify emails based on their content.

## Objectives

1. Apply Naive Bayes for text classification to classify emails as spam or not spam
2. Pre-process email data using TF-IDF and Bag of Words techniques to extract relevant features
3. Implement both Gaussian and Multinomial Naive Bayes algorithms
4. Evaluate model performance using comprehensive metrics (accuracy, precision, recall, F1-score, ROC-AUC)
5. Provide real-world testing capability for new email messages

## Project Structure

```
Spam_Email_Detection/
│
├── preprocessing.py    # Data preprocessing and feature extraction
├── model.py           # Model implementation (Multinomial & Gaussian NB)
├── evaluation.py      # Evaluation metrics and visualization
├── main.py            # Main execution pipeline
├── requirements.txt   # Python dependencies
└── README.md         # Project documentation
```

## Dataset Requirements

The project expects a CSV file named `spam.csv` with the following columns:
- `label`: Text labels ('ham' or 'spam')
- `message`: Email message text

The labels are automatically mapped:
- `ham` → 0 (Not Spam)
- `spam` → 1 (Spam)

### Getting the Dataset

You can obtain a spam email dataset from:
- **Kaggle**: [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **UCI ML Repository**: [Spambase Dataset](https://archive.ics.uci.edu/ml/datasets/spambase)
- Or use any CSV file with `label` and `message` columns

### Checking Your Dataset

Before running the main script, verify your dataset is properly formatted:

```bash
# Check dataset format and contents
python check_dataset.py

# Test data loading and preprocessing
python test_data_loading.py
```

These scripts will:
- Verify the file exists
- Check required columns are present
- Display data statistics
- Show sample messages
- Test preprocessing pipeline

## Installation

1. Clone or download this project
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Download NLTK stopwords (automatically handled by the code, but you can also run):
```python
import nltk
nltk.download('stopwords')
```

## Usage

### Basic Execution

Place your `spam.csv` file in the project directory and run:

```bash
python main.py
```

### Module Usage

#### 1. Preprocessing Module (`preprocessing.py`)

```python
from preprocessing import prepare_data

# Prepare data with TF-IDF features
data = prepare_data('spam.csv', feature_type='tfidf', max_features=5000)

# Access preprocessed data
X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
vectorizer = data['vectorizer']
```

#### 2. Model Module (`model.py`)

```python
from model import train_both_models

# Train both models
models = train_both_models(X_train, y_train)

multinomial_model = models['multinomial']
gaussian_model = models['gaussian']
```

#### 3. Evaluation Module (`evaluation.py`)

```python
from evaluation import evaluate_model, compare_models

# Evaluate a model
results = evaluate_model(model, X_test, y_test, model_name='My Model')

# Compare two models
comparison = compare_models(results_multinomial, results_gaussian)
```

#### 4. Real-world Testing

The `main.py` includes a function to test new emails:

```python
from main import predict_email

result = predict_email(
    model=multinomial_model,
    vectorizer=vectorizer,
    email_text="Your email message here",
    model_type='multinomial'
)

print(f"Prediction: {result['prediction']}")
print(f"Probability: {result['probability']:.4f}")
```

## Data Preprocessing Pipeline

1. **Label Mapping**: Convert text labels (ham/spam) to numerical (0/1)
2. **Text Cleaning**:
   - Convert to lowercase
   - Remove punctuation
   - Remove stopwords
3. **Feature Extraction**:
   - **Bag of Words (BoW)**: Count-based features using `CountVectorizer`
   - **TF-IDF**: Term frequency-inverse document frequency using `TfidfVectorizer`
4. **Train-Test Split**: 80% training, 20% testing (stratified)

## Model Implementation

### Multinomial Naive Bayes
- Suitable for discrete/count-based features
- Works directly with sparse matrices
- Uses Laplace smoothing (alpha parameter)

### Gaussian Naive Bayes
- Suitable for continuous features
- Automatically converts sparse matrices to dense arrays
- Assumes features follow Gaussian distribution

## Evaluation Metrics

The project provides comprehensive evaluation:

1. **Classification Metrics**:
   - Accuracy
   - Precision
   - Recall
   - F1 Score

2. **Visualizations**:
   - Confusion Matrix (heatmap)
   - ROC Curve with AUC score

3. **Model Comparison**:
   - Side-by-side comparison of both models
   - Best model identification for each metric

## Features

- ✅ Clean modular code structure
- ✅ Comprehensive data preprocessing
- ✅ Dual model implementation (Multinomial & Gaussian NB)
- ✅ Complete evaluation metrics
- ✅ Visualization (confusion matrix, ROC curve)
- ✅ Real-world testing functionality
- ✅ Interactive email testing
- ✅ Model comparison analysis

## Dependencies

- `pandas`: Data manipulation
- `numpy`: Numerical operations
- `scikit-learn`: Machine learning algorithms and utilities
- `matplotlib`: Plotting and visualization
- `seaborn`: Statistical visualization
- `nltk`: Natural language processing (stopwords)

## Expected Output

When running `main.py`, you will see:

1. Data loading and preprocessing information
2. Model training confirmation
3. Evaluation metrics for both models
4. Confusion matrices (visual)
5. ROC curves with AUC scores (visual)
6. Model comparison table
7. Sample email predictions
8. Option for interactive testing

## Notes

- The default feature extraction method is TF-IDF (can be changed to BoW in `prepare_data()`)
- Default maximum features: 5000 (adjustable)
- Default train-test split: 80-20 (adjustable)
- Models use default hyperparameters (can be customized in `model.py`)

## Future Enhancements

- Hyperparameter tuning
- Cross-validation
- Additional feature engineering
- Model persistence (save/load models)
- Web interface for email testing
- Support for other classification algorithms

## License

This project is for educational purposes.

## Author

Machine Learning Project - Spam Email Detection

