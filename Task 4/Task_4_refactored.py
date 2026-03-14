"""
Task 4: Advanced Credit Analysis with Probability of Default
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import pickle
import os


def load_and_explore_data(file_path):
    """
    Load and explore credit analysis data.
    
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


def prepare_features_and_target(df, scale_features=True):
    """
    Prepare features and target for modeling.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        scale_features (bool): Whether to scale features
        
    Returns:
        tuple: (features DataFrame, target Series, scaler if used)
    """
    X = df.drop(columns=["default"])
    y = df["default"]
    
    if scale_features:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns)
        return X, y, scaler
    else:
        return X, y, None


def train_random_forest_model(X, y, n_estimators=1000, random_state=42):
    """
    Train Random Forest classifier and evaluate performance.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        n_estimators (int): Number of trees
        random_state (int): Random seed
        
    Returns:
        tuple: (trained model, test features, test target, predictions)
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
    
    return rf, X_test, y_test, y_pred_prob


def analyze_credit_risks(model, X_test, y_test, pd_probs, risk_thresholds=[0.1, 0.3, 0.5, 0.7, 0.9]):
    """
    Analyze credit risks based on probability of default.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test target
        pd_probs: Probability of default predictions
        risk_thresholds: List of risk thresholds for analysis
        
    Returns:
        dict: Risk analysis results
    """
    results = pd.DataFrame({
        'actual_default': y_test.values,
        'pd_probability': pd_probs,
        'risk_score': pd_probs
    })
    
    risk_analysis = {}
    
    for threshold in risk_thresholds:
        high_risk_mask = results['pd_probability'] >= threshold
        high_risk_loans = results[high_risk_mask]
        
        risk_analysis[f'risk_threshold_{threshold}'] = {
            'total_loans': len(high_risk_loans),
            'actual_defaults': high_risk_loans['actual_default'].sum(),
            'default_rate': high_risk_loans['actual_default'].mean(),
            'avg_pd_probability': high_risk_loans['pd_probability'].mean()
        }
    
    return results, risk_analysis


def calculate_expected_loss_breakdown(model, X_test, y_test, pd_probs, loan_amounts, lgd=0.9):
    """
    Calculate expected loss breakdown by risk segments.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test target
        pd_probs: Probability of default predictions
        loan_amounts: Array of loan amounts
        lgd: Loss given default
        
    Returns:
        pd.DataFrame: Expected loss breakdown
    """
    results = pd.DataFrame({
        'pd_probability': pd_probs,
        'loan_amount': loan_amounts,
        'actual_default': y_test.values,
        'expected_loss': pd_probs * lgd * loan_amounts
    })
    
    # Create risk segments
    conditions = [
        (results['pd_probability'] < 0.1),
        (results['pd_probability'] >= 0.1) & (results['pd_probability'] < 0.3),
        (results['pd_probability'] >= 0.3) & (results['pd_probability'] < 0.5),
        (results['pd_probability'] >= 0.5) & (results['pd_probability'] < 0.7),
        (results['pd_probability'] >= 0.7)
    ]
    
    choices = ['Low', 'Moderate', 'High', 'Very High', 'Extreme']
    results['risk_segment'] = np.select(conditions, choices)
    
    # Calculate metrics by segment
    segment_analysis = results.groupby('risk_segment').agg({
        'pd_probability': ['mean', 'std'],
        'loan_amount': ['sum', 'mean'],
        'expected_loss': ['sum', 'mean'],
        'actual_default': ['sum', 'mean']
    }).round(4)
    
    return results, segment_analysis


def generate_portfolio_report(results, segment_analysis, risk_analysis):
    """
    Generate comprehensive portfolio risk report.
    
    Args:
        results: DataFrame with individual loan results
        segment_analysis: Risk segment analysis
        risk_analysis: Risk threshold analysis
        
    Returns:
        dict: Comprehensive report
    """
    report = {
        'portfolio_summary': {
            'total_loans': len(results),
            'total_exposure': results['loan_amount'].sum(),
            'total_expected_loss': results['expected_loss'].sum(),
            'actual_defaults': results['actual_default'].sum(),
            'overall_default_rate': results['actual_default'].mean(),
            'average_pd': results['pd_probability'].mean()
        },
        'risk_segment_analysis': segment_analysis.to_dict(),
        'risk_threshold_analysis': {k: v for k, v in risk_analysis.items()},
        'worst_performing_loans': results.nlargest(10, 'pd_probability')[[
            'pd_probability', 'loan_amount', 'expected_loss', 'actual_default'
        ]].to_dict('records')
    }
    
    return report


def save_model_and_scaler(model, scaler, model_filename="credit_analysis_model.pkl", 
                         scaler_filename="credit_scaler.pkl"):
    """
    Save trained model and scaler.
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        model_filename: Output filename for model
        scaler_filename: Output filename for scaler
    """
    with open(model_filename, 'wb') as file:
        pickle.dump(model, file)
    print(f"Model saved to {model_filename}")
    
    if scaler is not None:
        with open(scaler_filename, 'wb') as file:
            pickle.dump(scaler, file)
        print(f"Scaler saved to {scaler_filename}")


def load_model_and_scaler(model_filename="credit_analysis_model.pkl", 
                        scaler_filename="credit_scaler.pkl"):
    """
    Load trained model and scaler.
    
    Args:
        model_filename: Input filename for model
        scaler_filename: Input filename for scaler
        
    Returns:
        tuple: (loaded model, loaded scaler)
    """
    if not os.path.exists(model_filename):
        raise FileNotFoundError(f"Model file {model_filename} not found")
    
    with open(model_filename, 'rb') as file:
        model = pickle.load(file)
    print(f"Model loaded from {model_filename}")
    
    scaler = None
    if os.path.exists(scaler_filename):
        with open(scaler_filename, 'rb') as file:
            scaler = pickle.load(file)
        print(f"Scaler loaded from {scaler_filename}")
    
    return model, scaler


def main():
    """Main execution function."""
    # Load and explore data
    df = load_and_explore_data("Task 4/credit_analysis_data.csv")
    
    # Prepare features and target
    X, y, scaler = prepare_features_and_target(df, scale_features=True)
    
    # Train model
    model, X_test, y_test, pd_probs = train_random_forest_model(X, y)
    
    # Analyze credit risks
    results, risk_analysis = analyze_credit_risks(model, X_test, y_test, pd_probs)
    
    # Calculate expected loss breakdown
    test_loan_amounts = np.random.uniform(10000, 100000, size=len(y_test))
    detailed_results, segment_analysis = calculate_expected_loss_breakdown(
        model, X_test, y_test, pd_probs, test_loan_amounts
    )
    
    # Generate portfolio report
    report = generate_portfolio_report(detailed_results, segment_analysis, risk_analysis)
    
    # Print summary
    print("\n=== Portfolio Risk Summary ===")
    print(f"Total Loans: {report['portfolio_summary']['total_loans']}")
    print(f"Total Exposure: ${report['portfolio_summary']['total_exposure']:,.2f}")
    print(f"Total Expected Loss: ${report['portfolio_summary']['total_expected_loss']:,.2f}")
    print(f"Overall Default Rate: {report['portfolio_summary']['overall_default_rate']:.2%}")
    print(f"Average Probability of Default: {report['portfolio_summary']['average_pd']:.2%}")
    
    print("\n=== Risk Segment Analysis ===")
    print(segment_analysis)
    
    # Save model and scaler
    save_model_and_scaler(model, scaler)
    
    return report


if __name__ == "__main__":
    main()