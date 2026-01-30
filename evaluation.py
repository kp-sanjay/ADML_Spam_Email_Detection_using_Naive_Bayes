"""
Evaluation Module for Spam Email Detection

This module provides comprehensive evaluation metrics including:
- Accuracy, Precision, Recall, F1 Score
- Confusion Matrix
- ROC Curve and ROC-AUC Score
- Model comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, classification_report
)
from sklearn.naive_bayes import GaussianNB


def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
        
    Returns:
    --------
    dict
        Dictionary containing accuracy, precision, recall, and f1_score
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def print_metrics(y_true, y_pred, model_name='Model'):
    """
    Print classification metrics in a formatted way.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    model_name : str, default='Model'
        Name of the model for display
    """
    metrics = calculate_metrics(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"{model_name} Performance Metrics")
    print(f"{'='*50}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"{'='*50}\n")
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name='Model', save_path=None):
    """
    Plot and display confusion matrix.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    model_name : str, default='Model'
        Name of the model for display
    save_path : str, optional
        Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Ham (0)', 'Spam (1)'],
                yticklabels=['Ham (0)', 'Spam (1)'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_roc_curve(y_true, y_pred_proba, model_name='Model', save_path=None):
    """
    Plot ROC curve and calculate ROC-AUC score.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Prediction probabilities for positive class (spam)
    model_name : str, default='Model'
        Name of the model for display
    save_path : str, optional
        Path to save the plot
        
    Returns:
    --------
    float
        ROC-AUC score
    """
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    
    # Calculate ROC-AUC score
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    # Plot ROC curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    print(f"\nROC-AUC Score for {model_name}: {roc_auc:.4f}\n")
    
    return roc_auc


def evaluate_model(model, X_test, y_test, model_name='Model', 
                   plot_cm=True, plot_roc=True):
    """
    Comprehensive model evaluation.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_test : array-like or sparse matrix
        Test feature matrix
    y_test : array-like
        True test labels
    model_name : str, default='Model'
        Name of the model
    plot_cm : bool, default=True
        Whether to plot confusion matrix
    plot_roc : bool, default=True
        Whether to plot ROC curve
        
    Returns:
    --------
    dict
        Dictionary containing all metrics and predictions
    """
    # Make predictions
    # Convert to dense if Gaussian NB and sparse input
    if isinstance(model, GaussianNB) and hasattr(X_test, 'toarray'):
        X_test_dense = X_test.toarray()
    else:
        X_test_dense = X_test
    
    y_pred = model.predict(X_test_dense)
    y_pred_proba = model.predict_proba(X_test_dense)[:, 1]  # Probability of spam class
    
    # Calculate and print metrics
    metrics = print_metrics(y_test, y_pred, model_name)
    
    # Plot confusion matrix
    if plot_cm:
        plot_confusion_matrix(y_test, y_pred, model_name)
    
    # Plot ROC curve
    if plot_roc:
        roc_auc = plot_roc_curve(y_test, y_pred_proba, model_name)
        metrics['roc_auc'] = roc_auc
    
    # Add predictions to metrics
    metrics['y_pred'] = y_pred
    metrics['y_pred_proba'] = y_pred_proba
    
    return metrics


def compare_models(results_multinomial, results_gaussian):
    """
    Compare performance of Multinomial and Gaussian Naive Bayes models.
    
    Parameters:
    -----------
    results_multinomial : dict
        Evaluation results for Multinomial NB
    results_gaussian : dict
        Evaluation results for Gaussian NB
        
    Returns:
    --------
    pandas.DataFrame
        Comparison table
    """
    import pandas as pd
    
    comparison_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC'],
        'Multinomial NB': [
            results_multinomial['accuracy'],
            results_multinomial['precision'],
            results_multinomial['recall'],
            results_multinomial['f1_score'],
            results_multinomial.get('roc_auc', 'N/A')
        ],
        'Gaussian NB': [
            results_gaussian['accuracy'],
            results_gaussian['precision'],
            results_gaussian['recall'],
            results_gaussian['f1_score'],
            results_gaussian.get('roc_auc', 'N/A')
        ]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    
    print("\n" + "="*60)
    print("MODEL COMPARISON: Multinomial NB vs Gaussian NB")
    print("="*60)
    print(df_comparison.to_string(index=False))
    print("="*60 + "\n")
    
    # Determine winner for each metric
    print("Best Model for each Metric:")
    print("-" * 40)
    metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score']
    for metric in metrics_to_compare:
        mult_val = results_multinomial[metric]
        gauss_val = results_gaussian[metric]
        if mult_val > gauss_val:
            print(f"{metric.capitalize()}: Multinomial NB ({mult_val:.4f} > {gauss_val:.4f})")
        elif gauss_val > mult_val:
            print(f"{metric.capitalize()}: Gaussian NB ({gauss_val:.4f} > {mult_val:.4f})")
        else:
            print(f"{metric.capitalize()}: Tie ({mult_val:.4f})")
    
    if 'roc_auc' in results_multinomial and 'roc_auc' in results_gaussian:
        mult_auc = results_multinomial['roc_auc']
        gauss_auc = results_gaussian['roc_auc']
        if mult_auc > gauss_auc:
            print(f"ROC-AUC: Multinomial NB ({mult_auc:.4f} > {gauss_auc:.4f})")
        elif gauss_auc > mult_auc:
            print(f"ROC-AUC: Gaussian NB ({gauss_auc:.4f} > {mult_auc:.4f})")
        else:
            print(f"ROC-AUC: Tie ({mult_auc:.4f})")
    
    print("-" * 40 + "\n")
    
    return df_comparison

