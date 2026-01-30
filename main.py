"""
Main Execution Module for Spam Email Detection

This module orchestrates the complete pipeline:
1. Data preprocessing
2. Model training
3. Model evaluation
4. Real-world testing
"""

import pandas as pd
import numpy as np
from preprocessing import prepare_data, clean_text
from model import train_both_models, predict, predict_proba
from evaluation import evaluate_model, compare_models


def predict_email(model, vectorizer, email_text, model_type='multinomial'):
    """
    Predict whether a new email is spam or not spam.
    
    Parameters:
    -----------
    model : sklearn model
        Trained Naive Bayes model
    vectorizer : sklearn vectorizer
        Fitted vectorizer (CountVectorizer or TfidfVectorizer)
    email_text : str
        Raw email message text
    model_type : str, default='multinomial'
        Type of model: 'multinomial' or 'gaussian'
        
    Returns:
    --------
    dict
        Dictionary containing:
        - 'prediction': 'Spam' or 'Not Spam'
        - 'probability': Probability of being spam
        - 'label': 0 (ham) or 1 (spam)
    """
    # Clean the email text
    cleaned_text = clean_text(email_text)
    
    # Transform the text using the fitted vectorizer
    text_vector = vectorizer.transform([cleaned_text])
    
    # Make prediction
    if model_type == 'gaussian':
        # Convert to dense for Gaussian NB
        text_vector = text_vector.toarray()
    
    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector)[0][1]  # Probability of spam
    
    result = {
        'label': int(prediction),
        'prediction': 'Spam' if prediction == 1 else 'Not Spam',
        'probability': float(probability)
    }
    
    return result


def interactive_testing(multinomial_model, gaussian_model, vectorizer, feature_type):
    """
    Interactive function for testing new emails.
    
    Parameters:
    -----------
    multinomial_model : sklearn model
        Trained Multinomial NB model
    gaussian_model : sklearn model
        Trained Gaussian NB model
    vectorizer : sklearn vectorizer
        Fitted vectorizer
    feature_type : str
        Type of features used ('bow' or 'tfidf')
    """
    print("\n" + "="*60)
    print("REAL-WORLD EMAIL TESTING")
    print("="*60)
    print("Enter email messages to test (type 'quit' to exit)")
    print("-"*60)
    
    while True:
        email = input("\nEnter email message: ")
        
        if email.lower() == 'quit':
            break
        
        if not email.strip():
            print("Please enter a valid email message.")
            continue
        
        # Predict using Multinomial NB
        result_mult = predict_email(multinomial_model, vectorizer, email, 'multinomial')
        
        # Predict using Gaussian NB
        result_gauss = predict_email(gaussian_model, vectorizer, email, 'gaussian')
        
        print("\n" + "-"*60)
        print("PREDICTION RESULTS:")
        print("-"*60)
        print(f"Multinomial NB: {result_mult['prediction']} "
              f"(Probability: {result_mult['probability']:.4f})")
        print(f"Gaussian NB:    {result_gauss['prediction']} "
              f"(Probability: {result_gauss['probability']:.4f})")
        print("-"*60)


def main():
    """
    Main execution function for the complete spam detection pipeline.
    """
    print("="*60)
    print("SPAM EMAIL DETECTION USING NAIVE BAYES")
    print("="*60)
    
    # Step 1: Data Preprocessing
    print("\n[Step 1] Loading and preprocessing data...")
    print("-"*60)
    
    # Note: Update this path to your dataset location
    dataset_path = 'spam.csv'
    
    try:
        # Prepare data with TF-IDF features
        data_tfidf = prepare_data(
            file_path=dataset_path,
            feature_type='tfidf',
            max_features=5000,
            test_size=0.2
        )
        
        print(f"Dataset loaded successfully!")
        print(f"Training samples: {data_tfidf['X_train'].shape[0]}")
        print(f"Test samples: {data_tfidf['X_test'].shape[0]}")
        print(f"Features: {data_tfidf['X_train'].shape[1]}")
        print(f"Feature type: {data_tfidf['feature_type'].upper()}")
        
    except FileNotFoundError:
        print(f"Error: Dataset file '{dataset_path}' not found!")
        print("Please ensure the spam.csv file is in the project directory.")
        return
    except KeyError as e:
        print(f"Error: Column not found in dataset!")
        print(f"Details: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Run: python diagnose_csv.py (to see your CSV structure)")
        print("2. Run: python check_dataset.py (to verify dataset format)")
        print("3. Ensure your CSV has columns named 'label' and 'message'")
        return
    except ValueError as e:
        print(f"Error: Invalid data format!")
        print(f"Details: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check that 'label' column contains 'ham' or 'spam' values")
        print("2. Run: python check_dataset.py (to verify dataset format)")
        return
    except Exception as e:
        print(f"Error loading data: {type(e).__name__}: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Run: python diagnose_csv.py (to see your CSV structure)")
        print("2. Run: python check_dataset.py (to verify dataset format)")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Model Training
    print("\n[Step 2] Training models...")
    print("-"*60)
    
    models = train_both_models(
        data_tfidf['X_train'],
        data_tfidf['y_train'],
        alpha=1.0
    )
    
    print("✓ Multinomial Naive Bayes trained")
    print("✓ Gaussian Naive Bayes trained")
    
    # Step 3: Model Evaluation
    print("\n[Step 3] Evaluating models...")
    print("-"*60)
    
    # Evaluate Multinomial NB
    print("\nEvaluating Multinomial Naive Bayes:")
    results_multinomial = evaluate_model(
        models['multinomial'],
        data_tfidf['X_test'],
        data_tfidf['y_test'],
        model_name='Multinomial Naive Bayes',
        plot_cm=True,
        plot_roc=True
    )
    
    # Evaluate Gaussian NB
    print("\nEvaluating Gaussian Naive Bayes:")
    results_gaussian = evaluate_model(
        models['gaussian'],
        data_tfidf['X_test'],
        data_tfidf['y_test'],
        model_name='Gaussian Naive Bayes',
        plot_cm=True,
        plot_roc=True
    )
    
    # Step 4: Model Comparison
    print("\n[Step 4] Comparing models...")
    print("-"*60)
    comparison_df = compare_models(results_multinomial, results_gaussian)
    
    # Step 5: Real-world Testing
    print("\n[Step 5] Real-world testing...")
    print("-"*60)
    
    # Test with sample emails
    sample_emails = [
        "Congratulations! You've won a $1000 gift card. Click here to claim now!",
        "Hi, just wanted to check if we're still meeting tomorrow at 3pm?",
        "URGENT: Your account will be suspended. Verify your information immediately!",
        "Thanks for your email. I'll get back to you soon."
    ]
    
    print("\nTesting with sample emails:")
    print("="*60)
    
    for i, email in enumerate(sample_emails, 1):
        print(f"\nSample Email {i}:")
        print(f"Text: {email}")
        
        result_mult = predict_email(
            models['multinomial'],
            data_tfidf['vectorizer'],
            email,
            'multinomial'
        )
        
        result_gauss = predict_email(
            models['gaussian'],
            data_tfidf['vectorizer'],
            email,
            'gaussian'
        )
        
        print(f"Multinomial NB: {result_mult['prediction']} "
              f"(Prob: {result_mult['probability']:.4f})")
        print(f"Gaussian NB:    {result_gauss['prediction']} "
              f"(Prob: {result_gauss['probability']:.4f})")
        print("-"*60)
    
    # Interactive testing
    print("\n" + "="*60)
    user_input = input("Would you like to test your own emails? (yes/no): ")
    if user_input.lower() in ['yes', 'y']:
        interactive_testing(
            models['multinomial'],
            models['gaussian'],
            data_tfidf['vectorizer'],
            data_tfidf['feature_type']
        )
    
    print("\n" + "="*60)
    print("Pipeline execution completed!")
    print("="*60)


if __name__ == "__main__":
    main()

