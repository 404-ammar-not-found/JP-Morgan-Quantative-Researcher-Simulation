# JP Morgan Quantitative Researcher Simulation

This repository contains a collection of quantitative analysis tasks completed as part of a JP Morgan quantitative researcher simulation. The projects demonstrate skills in financial modeling, data analysis, machine learning, and risk assessment.

## Project Overview

### Task 1: Natural Gas Price Analysis and Interpolation
- **File**: `Task_1_refactored.py`
- **Description**: Analyzes natural gas price data, performs cubic spline interpolation to fill missing daily values, and builds a regression model with seasonal components for price prediction.
- **Key Features**:
  - Cubic spline interpolation for daily price data
  - Linear regression with seasonal components (sinusoidal terms)
  - Future price prediction for 365 days
  - Visualization of original, interpolated, and predicted data

### Task 2: Gas Storage Contract Valuation
- **File**: `Task 2/task_2.py`
- **Description**: Calculates the value of a gas storage contract by modeling injection and withdrawal operations with consideration of storage costs and capacity constraints.
- **Key Features**:
  - Chronological event processing
  - Storage capacity and cost modeling
  - Cash flow calculation for gas operations
  - Input validation and error handling

### Task 3: Credit Risk Modeling with Random Forest
- **File**: `Task_3_refactored.py`
- **Description**: Implements a machine learning model to predict loan defaults using a Random Forest classifier and calculates expected loss.
- **Key Features**:
  - Random Forest classifier training and evaluation
  - Expected Loss calculation with Loss Given Default (LGD)
  - Model persistence with pickle
  - New loan application risk assessment

### Task 4: Advanced Credit Analysis with Probability of Default
- **File**: `Task_4_refactored.py`
- **Description**: Enhanced credit risk analysis with comprehensive portfolio risk assessment, risk segmentation, and detailed expected loss breakdown.
- **Key Features**:
  - Feature scaling with StandardScaler
  - Risk segmentation (Low, Moderate, High, Very High, Extreme)
  - Portfolio risk reporting and analysis
  - Probability of Default (PD) modeling
  - Model and scaler persistence

## Installation and Requirements

To run any of the scripts, install the required Python packages:

```bash
pip install pandas numpy matplotlib scipy scikit-learn
```

## Usage Instructions

### Task 1: Natural Gas Price Analysis
```bash
python Task_1_refactored.py
```
This script will:
- Load and interpolate natural gas price data
- Fit a regression model with seasonal components
- Predict future prices for one year
- Display visualizations of the analysis

### Task 2: Gas Storage Valuation
```bash
python Task 2/task_2.py
```
To use the gas storage valuation function:
```python
from Task_2.task_2 import price_gas_storage

# Example usage
injection_dates = ['2023-01-01', '2023-01-15']
withdrawal_dates = ['2023-02-01', '2023-02-15']
prices = pd.Series([10, 12, 11, 13], index=pd.to_datetime(['2023-01-01', '2023-01-15', '2023-02-01', '2023-02-15']))
rates = {'injection': 1000, 'withdrawal': 800}
max_volume = 10000
storage_cost_per_unit = 0.1

value = price_gas_storage(injection_dates, withdrawal_dates, prices, rates, max_volume, storage_cost_per_unit)
print(f"Storage contract value: ${value:,.2f}")
```

### Task 3: Credit Risk Modeling
```bash
python Task_3_refactored.py
```
This script will:
- Load and explore loan data
- Train a Random Forest classifier
- Evaluate model performance
- Predict risk for new loan applications
- Save the trained model for future use

### Task 4: Advanced Credit Analysis
```bash
python Task_4_refactored.py
```
This script will:
- Load and preprocess credit analysis data
- Train an enhanced credit risk model
- Generate comprehensive portfolio risk reports
- Analyze risk segments and thresholds
- Save both model and preprocessing scaler

## Key Technologies and Libraries

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib**: Data visualization
- **scipy**: Scientific computing (interpolation)
- **scikit-learn**: Machine learning algorithms
- **pickle**: Model persistence

## Code Quality

All code has been refactored to follow:
- PEP 8 style guidelines
- Minimal, meaningful comments
- Proper documentation with docstrings
- Error handling and input validation
- Modular, reusable functions

## Data Files

- `Task 1/Nat_Gas.csv`: Natural gas price data
- `Task 2/customer_loan_data.csv`: Customer loan data
- `Task 3/customer_loan_data.csv`: Customer loan data
- `Task 4/credit_analysis_data.csv`: Credit analysis data

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome. Please ensure all code follows PEP 8 standards and includes appropriate documentation.