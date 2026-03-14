"""
Task 1: Natural Gas Price Analysis and Interpolation
"""

import pandas as pd
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt


def load_and_interpolate_data(file_path):
    """
    Load natural gas data and perform cubic spline interpolation.
    
    Args:
        file_path (str): Path to CSV file containing gas price data
        
    Returns:
        tuple: (original DataFrame, interpolated DataFrame)
    """
    df = pd.read_csv(file_path)
    df["Dates"] = pd.to_datetime(df["Dates"])
    df = df.sort_values("Dates")
    
    t0 = df["Dates"].min()
    t = (df["Dates"] - t0).dt.days.values
    prices = df["Prices"].values
    
    spline = CubicSpline(t, prices, extrapolate=True)
    
    all_dates = pd.date_range(
        start=df["Dates"].min(),
        end=df["Dates"].max(),
        freq="D"
    )
    
    t_all = (all_dates - t0).days
    pred_prices = spline(t_all)
    
    daily_df = pd.DataFrame({
        "Date": all_dates,
        "Price": pred_prices
    })
    
    return df, daily_df


def fit_regression_model(daily_df):
    """
    Fit linear regression with seasonal components to price data.
    
    Args:
        daily_df (pd.DataFrame): DataFrame with Date and Price columns
        
    Returns:
        tuple: (trained model, array of predictions, mean squared error)
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error
    
    t0 = daily_df["Date"].min()
    t_daily = (daily_df["Date"] - t0).dt.days.values
    y_daily = daily_df["Price"].values
    
    omega = 2 * np.pi / 365
    
    X_daily = np.column_stack([
        t_daily,
        np.sin(omega * t_daily),
        np.cos(omega * t_daily)
    ])
    
    model = LinearRegression()
    model.fit(X_daily, y_daily)
    
    pred_daily = model.predict(X_daily)
    mse_daily = mean_squared_error(y_daily, pred_daily)
    
    return model, pred_daily, mse_daily


def predict_future_prices(model, daily_df, days_ahead=365):
    """
    Predict future prices using trained model.
    
    Args:
        model: Trained regression model
        daily_df (pd.DataFrame): Historical daily data
        days_ahead (int): Number of days to predict
        
    Returns:
        pd.DataFrame: Future predictions
    """
    last_date = daily_df["Date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        end=last_date + pd.Timedelta(days=days_ahead),
        freq="D"
    )
    
    t0 = daily_df["Date"].min()
    t_future = (future_dates - t0).days.values
    omega = 2 * np.pi / 365
    
    X_future = np.column_stack([
        t_future,
        np.sin(omega * t_future),
        np.cos(omega * t_future)
    ])
    
    pred_future = model.predict(X_future)
    
    future_df = pd.DataFrame({
        "Date": future_dates,
        "Price": pred_future
    })
    
    return future_df


def plot_results(original_df, daily_df, pred_daily, future_df=None):
    """
    Plot price analysis results.
    
    Args:
        original_df (pd.DataFrame): Original data
        daily_df (pd.DataFrame): Interpolated daily data
        pred_daily (array): Model predictions for daily data
        future_df (pd.DataFrame, optional): Future predictions
    """
    plt.figure(figsize=(12, 6))
    
    plt.plot(daily_df["Date"], pred_daily, label="Linear Regression", color="green")
    plt.scatter(daily_df["Date"], daily_df["Price"], label="Interpolated Data", color="red", zorder=5, s=1)
    plt.scatter(original_df["Dates"], original_df["Prices"], label="Original Data", color="blue", zorder=5, s=10)
    
    if future_df is not None:
        plt.plot(future_df["Date"], future_df["Price"], label="Future Predictions", color="purple", linestyle="--")
    
    plt.title("Natural Gas Prices Analysis")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid()
    plt.show()


def main():
    """Main execution function."""
    original_df, daily_df = load_and_interpolate_data("Task 1/Nat_Gas.csv")
    model, pred_daily, mse = fit_regression_model(daily_df)
    
    print(f"Model MSE: {mse:.4f}")
    
    future_df = predict_future_prices(model, daily_df)
    plot_results(original_df, daily_df, pred_daily, future_df)


if __name__ == "__main__":
    main()