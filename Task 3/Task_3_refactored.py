"""
Task 3: Credit Risk Modeling with Random Forest
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import pickle
import os


def load_and_explore_data(file_path):
    """
    Load and perform initial exploration of loan data.
    
    Args:
        file_path (str): Path to CSV file
        
    Returns:
        pd.DataFrame: Loaded DataFrame
    """
    df = pd.read_csv(file_path)
    
    print("Data Information:")
    df.info()
    print("\nDescriptive Statistics:")
    print(df.describe())
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    return df


def prepare_features_and_target(df):
    """
    Prepare features and target for modeling.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        
    Returns:
        tuple: (features DataFrame, target Series)
    """
    X = df.drop(columns=["default"])
    y = df["default"]
    return X, y


def train_random_forest_model(X, y, n_estimators=1000, random_state=42):
    """
    Train Random Forest classifier.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        n_estimators (int): Number of trees
        random_state (int): Random seed
        
    Returns:
        tuple: (trained model, predictions)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        random_state=random_state
    )
    
    rf.fit(X_train, y_train)
    y_pred_prob = rf.predict_proba(X_test)[:, 1]
    
    auc_score = roc_auc_score(y_test, y_pred_prob)
    print(f"Random Forest AUC: {auc_score:.4f}")
    
    return rf, X_test, y_test


def calculate_expected_loss(model, X, loan_amounts, lgd=0.9):
    """
    Calculate expected loss for loans.
    
    Args:
        model: Trained classifier
        X (pd.DataFrame): Features for new loans
        loan_amounts (np.array): Loan amounts
        lgd (float): Loss given default
        
    Returns:
        np.array: Expected losses for each loan
    """
    pd_probs = model.predict_proba(X)[:, 1]
    return pd_probs * lgd * loan_amounts


def evaluate_model_performance(model, X_test, y_test, test_loan_amounts):
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test target
        test_loan_amounts: Loan amounts for test data
    """
    # Calculate AUC
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_prob)
    print(f"Model AUC Score: {auc_score:.4f}")
    
    # Calculate expected losses
    expected_losses = calculate_expected_loss(model, X_test, test_loan_amounts)
    avg_expected_loss = np.mean(expected_losses)
    
    print(f"Average Expected Loss: ${avg_expected_loss:,.2f}")
    print(f"Total Expected Loss: ${np.sum(expected_losses):,.2f}")


def predict_new_loans(model, new_loans_data, loan_amounts):
    """
    Predict default risk for new loans.
    
    Args:
        model: Trained classifier
        new_loans_data (pd.DataFrame): New loan applications
        loan_amounts (np.array): Corresponding loan amounts
        
    Returns:
        pd.DataFrame: Results with predictions and expected losses
    """
    default_probs = model.predict_proba(new_loans_data)[:, 1]
    expected_losses = calculate_expected_loss(model, new_loans_data, loan_amounts)
    
    results = pd.DataFrame({
        'loan_data': new_loans_data.to_dict('records'),
        'loan_amount': loan_amounts,
        'default_probability': default_probs,
        'expected_loss': expected_losses
    })
    
    return results


def save_model(model, filename="credit_model.pkl"):
    """
    Save trained model to file.
    
    Args:
        model: Trained model
        filename (str): Output filename
    """
    with open(filename, 'wb') as file:
        pickle.dump(model, file)
    print(f"Model saved to {filename}")


def load_model(filename="credit_model.pkl"):
    """
    Load trained model from file.
    
    Args:
        filename (str): Input filename
        
    Returns:
        loaded model
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Model file {filename} not found")
    
    with open(filename, 'rb') as file:
        model = pickle.load(file)
    print(f"Model loaded from {filename}")
    return model


def main():
    """Main execution function."""
    # Load and explore data
    df = load_and_explore_data("Task 3/customer_loan_data.csv")
    
    # Prepare features and target
    X, y = prepare_features_and_target(df)
    
    # Train model
    model, X_test, y_test = train_random_forest_model(X, y)
    
    # Evaluate model
    test_loan_amounts = np.random.uniform(5000, 50000, size=len(y_test))
    evaluate_model_performance(model, X_test, y_test, test_loan_amounts)
    
    # Predict new loans
    new_loans = pd.DataFrame({
        "income": [50000, 100000, 75000],
        "outstanding_loans": [20000, 50000, 40000],
        "credit_score": [650, 720, 580],
        "age": [30, 45, 28],
    })
    
    loan_amounts = np.array([10000, 25000, 15000])
    results = predict_new_loans(model, new_loans, loan_amounts)
    
    print("\nNew Loan Predictions:")
    print(results)
    
    # Save model
    save_model(model)


if __name__ == "__main__":
    main()