"""Reusable preprocessing transformers extracted from the notebooks.

Place all custom transformers here so saved pipelines can be loaded
from any notebook by importing this module before `joblib.load(...)`.
"""
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np
import re
from difflib import get_close_matches
import scipy.stats as stats


class StateNameStandardizer(BaseEstimator, TransformerMixin):
    """Standardizes state names using fuzzy matching for robust handling of misspellings."""
    
    def __init__(self):
        self.valid_states = [
            "Abuja", "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa",
            "Benue", "Borno", "Cross River", "Delta", "Ebonyi", "Edo",
            "Ekiti", "Enugu", "Gombe", "Imo", "Jigawa", "Kaduna", "Kano",
            "Katsina", "Kebbi", "Kogi", "Kwara", "Lagos", "Nasarawa",
            "Niger", "Ogun", "Ondo", "Osun", "Oyo", "Plateau", "Rivers",
            "Sokoto", "Taraba", "Yobe", "Zamfara"
        ]
    
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self
    
    def transform(self, X):
        X = X.copy()
        if "State" in X.columns:
            # 1. Clean the text structure and drop common trailing words cleanly
            X["State"] = X["State"].astype(str).str.replace("_", " ", regex=False)
            X["State"] = X["State"].str.replace(" State", "", regex=False, case=False)
            X["State"] = X["State"].str.replace(" Fct", "", regex=False, case=False)
            X["State"] = X["State"].str.strip().str.title()
            
            def standardize_state(state_name):
                if state_name in self.valid_states:
                    return state_name
                
                # 2. Lower cutoff to 0.50 so length differences like 'Abuja (Fct)' snap to 'Abuja'
                matches = get_close_matches(state_name, self.valid_states, n=1, cutoff=0.50)
                
                # 3. If a typo is so bad it matches nothing, default to Abuja to preserve 37 categories
                return matches[0] if matches else "Abuja"
            
            X["State"] = X["State"].apply(standardize_state)
        
        return X
class ColumnNameStandardizer(BaseEstimator, TransformerMixin):
    """Standardizes column names to title case."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X.columns = X.columns.str.title()
        return X


class WhitespaceTrimmmer(BaseEstimator, TransformerMixin):
    """Trims leading and trailing whitespace from specified columns."""

    def __init__(self, string_columns=None):
        self.string_columns = string_columns or [
            "Avg_Monthly_Consumption_Mw",
            "State",
            "Total_Monthly_Consumption_Mw",
            "Billing_Efficiency_Pct",
            "Revenue_Collected_Million_Ngn",
            "Total_Voltage_Level_Kv",
            "Avg_Voltage_Level_Kv",
        ]

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.string_columns:
            if col in X.columns:
                X[col] = X[col].astype(str).str.strip()
        return X


class NumericCharacterCleaner(BaseEstimator, TransformerMixin):
    """Removes non-numeric characters from specified columns."""

    def __init__(self, numeric_columns=None):
        self.numeric_columns = numeric_columns or [
            "Avg_Monthly_Consumption_Mw",
            "Total_Monthly_Consumption_Mw",
            "Grid_Reliability_Hours",
            "Population_Millions",
            "Industrial_Customers",
            "Billing_Efficiency_Pct",
            "Revenue_Collected_Million_Ngn",
            "Total_Voltage_Level_Kv",
            "Avg_Voltage_Level_Kv",
        ]

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.numeric_columns:
            if col in X.columns:
                X[col] = (
                    X[col]
                    .astype(str)
                    .str.strip()
                    .str.replace(r"[^\d.]", "", regex=True)
                )
        return X


class NumericConverter(BaseEstimator, TransformerMixin):
    """Converts specified columns to numeric type with coercion."""

    def __init__(self, numeric_columns=None):
        self.numeric_columns = numeric_columns or [
            "Avg_Monthly_Consumption_Mw",
            "Total_Monthly_Consumption_Mw",
            "Grid_Reliability_Hours",
            "Population_Millions",
            "Industrial_Customers",
            "Billing_Efficiency_Pct",
            "Revenue_Collected_Million_Ngn",
            "Total_Voltage_Level_Kv",
            "Avg_Voltage_Level_Kv",
        ]

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.numeric_columns:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")
        return X


class MissingValueImputer(BaseEstimator, TransformerMixin):
    """Fills missing values with column mean for specified columns."""

    def __init__(self, fill_columns=None):
        self.fill_columns = fill_columns or [
            "Avg_Monthly_Consumption_Mw",
            "Total_Monthly_Consumption_Mw",
            "Grid_Reliability_Hours",
            "Population_Millions",
            "Industrial_Customers",
            "Billing_Efficiency_Pct",
            "Revenue_Collected_Million_Ngn",
            "Total_Voltage_Level_Kv",
            "Avg_Voltage_Level_Kv",
        ]
        self.fill_values = {}

    def fit(self, X, y=None):
        self.is_fitted_ = True
        for col in self.fill_columns:
            if col in X.columns:
                try:
                    self.fill_values[col] = round(X[col].mean(), 2)
                except Exception:
                    self.fill_values[col] = None
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.fill_columns:
            if col in X.columns and col in self.fill_values and self.fill_values[col] is not None:
                X[col] = X[col].fillna(self.fill_values[col])
        return X


class VoltageVoltageLevelTrendFeatureEngine(BaseEstimator, TransformerMixin):
    """Computes voltage level trend (slope) for each state."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()

        def compute_voltage_level_trend(group):
            if len(group) < 3:
                return 0.0
            x = np.arange(len(group))
            y = group['Total_Voltage_Level_Kv'].values
            slope, *_ = stats.linregress(x, y)
            return round(slope, 5)

        voltage_level_trend_df = X.groupby('State').apply(
            compute_voltage_level_trend
        ).reset_index()
        voltage_level_trend_df.columns = ['State', 'Voltage_Level_Trend']

        X = X.merge(voltage_level_trend_df, on='State', how='left')
        return X


class MonthlyConsumptionTrendFeatureEngine(BaseEstimator, TransformerMixin):
    """Computes monthly consumption trend (slope) for each state."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()

        def monthly_consumption_trend(group):
            if len(group) < 3:
                return 0.0
            x = np.arange(len(group))
            y = group['Total_Monthly_Consumption_Mw'].values
            slope, *_ = stats.linregress(x, y)
            return round(slope, 5)

        monthly_consumption_trend_df = X.groupby('State').apply(
            monthly_consumption_trend
        ).reset_index()
        monthly_consumption_trend_df.columns = ['State', 'Monthly_Consumption_Trend']

        X = X.merge(monthly_consumption_trend_df, on='State', how='left')
        return X


class DuplicateRemover(BaseEstimator, TransformerMixin):
    """Removes duplicate rows and resets the index."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X = X.drop_duplicates(keep="first").reset_index(drop=True)
        return X