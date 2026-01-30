"""
Model Implementation Module for Spam Email Detection

This module implements both:
- Multinomial Naive Bayes (for sparse text features)
- Gaussian Naive Bayes (for dense features)
"""

import numpy as np
from sklearn.naive_bayes import MultinomialNB, GaussianNB


def train_multinomial_nb(X_train, y_train, alpha=1.0):
    """
    Train Multinomial Naive Bayes model.
    
    Multinomial Naive Bayes is suitable for discrete features like word counts
    or TF-IDF values. It works directly with sparse matrices.
    
    Parameters:
    -----------
    X_train : sparse matrix or array
        Training feature matrix
    y_train : array-like
        Training labels
    alpha : float, default=1.0
        Smoothing parameter (Laplace smoothing)
        
    Returns:
    --------
    sklearn.naive_bayes.MultinomialNB
        Trained Multinomial Naive Bayes model
    """
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_gaussian_nb(X_train, y_train):
    """
    Train Gaussian Naive Bayes model.
    
    Gaussian Naive Bayes requires dense arrays. If input is sparse,
    it will be converted to dense using toarray().
    
    Parameters:
    -----------
    X_train : sparse matrix or array
        Training feature matrix (will be converted to dense if sparse)
    y_train : array-like
        Training labels
        
    Returns:
    --------
    sklearn.naive_bayes.GaussianNB
        Trained Gaussian Naive Bayes model
    """
    # Convert sparse matrix to dense array if needed
    if hasattr(X_train, 'toarray'):
        X_train_dense = X_train.toarray()
    else:
        X_train_dense = X_train
    
    model = GaussianNB()
    model.fit(X_train_dense, y_train)
    return model


def predict(model, X_test):
    """
    Make predictions using trained model.
    
    Parameters:
    -----------
    model : sklearn model
        Trained Naive Bayes model
    X_test : sparse matrix or array
        Test feature matrix
        
    Returns:
    --------
    numpy.ndarray
        Predicted labels
    """
    # Convert to dense if Gaussian NB and sparse input
    if isinstance(model, GaussianNB) and hasattr(X_test, 'toarray'):
        X_test_dense = X_test.toarray()
    else:
        X_test_dense = X_test
    
    predictions = model.predict(X_test_dense)
    return predictions


def predict_proba(model, X_test):
    """
    Get prediction probabilities.
    
    Parameters:
    -----------
    model : sklearn model
        Trained Naive Bayes model
    X_test : sparse matrix or array
        Test feature matrix
        
    Returns:
    --------
    numpy.ndarray
        Prediction probabilities for each class
    """
    # Convert to dense if Gaussian NB and sparse input
    if isinstance(model, GaussianNB) and hasattr(X_test, 'toarray'):
        X_test_dense = X_test.toarray()
    else:
        X_test_dense = X_test
    
    probabilities = model.predict_proba(X_test_dense)
    return probabilities


def train_both_models(X_train, y_train, alpha=1.0):
    """
    Train both Multinomial and Gaussian Naive Bayes models.
    
    Parameters:
    -----------
    X_train : sparse matrix or array
        Training feature matrix
    y_train : array-like
        Training labels
    alpha : float, default=1.0
        Smoothing parameter for Multinomial NB
        
    Returns:
    --------
    dict
        Dictionary containing:
        - 'multinomial': Trained Multinomial NB model
        - 'gaussian': Trained Gaussian NB model
    """
    multinomial_model = train_multinomial_nb(X_train, y_train, alpha)
    gaussian_model = train_gaussian_nb(X_train, y_train)
    
    return {
        'multinomial': multinomial_model,
        'gaussian': gaussian_model
    }

