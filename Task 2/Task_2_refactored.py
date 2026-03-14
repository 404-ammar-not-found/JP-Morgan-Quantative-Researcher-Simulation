import numpy as np
import pandas as pd

def price_gas_storage(
    injection_dates,        
    withdrawal_dates,      
    prices,                
    rates,                  
    max_volume,            
    storage_cost_per_unit   
):
    """
    Calculate the value of a gas storage contract with zero interest rate and no delays.
    """
    # Ensure prices is a Series with Date index
    if not isinstance(prices, pd.Series):
        raise ValueError("prices must be a pandas Series indexed by dates")
    
    # Track storage level
    storage_level = 0.0
    total_value = 0.0

    # Combine all events and sort chronologically
    events = []
    for d in injection_dates:
        events.append((pd.Timestamp(d), 'inject'))
    for d in withdrawal_dates:
        events.append((pd.Timestamp(d), 'withdraw'))
    events.sort(key=lambda x: x[0])  # sort by date

    # Go through events chronologically
    for i, (date, action) in enumerate(events):
        if date not in prices.index:
            raise ValueError(f"Price for date {date} not found in price series")
        price = prices[date]

        if action == 'inject':
            # How much we can inject today without exceeding max_volume
            available_space = max_volume - storage_level
            volume = min(rates['injection'], available_space)
            cashflow = -volume * price  # pay to buy gas
            storage_level += volume
        elif action == 'withdraw':
            # How much we can withdraw today without exceeding storage
            volume = min(rates['withdrawal'], storage_level)
            cashflow = volume * price  # sell gas
            storage_level -= volume
        else:
            raise ValueError("Unknown action")

        # Add storage costs for this day (charged on current storage level)
        storage_cost = storage_level * storage_cost_per_unit
        cashflow -= storage_cost

        total_value += cashflow

    return total_value