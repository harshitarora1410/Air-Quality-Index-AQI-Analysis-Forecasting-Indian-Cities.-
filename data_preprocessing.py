import pandas as pd
import numpy as np
from datetime import datetime
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(file_path="data/combined_aqi_data.csv"):
    """Load combined dataset"""
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip().str.lower() 
        logger.info(f"Loaded dataset with {len(df)} records")
        return df
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        return None


def map_city_to_state(df):
    city_to_state = {
        'Delhi': 'Delhi',
        'Mumbai': 'Maharashtra',
        'Kolkata': 'West Bengal',
        'Chennai': 'Tamil Nadu',
        'Bangalore': 'Karnataka',
        'Hyderabad': 'Telangana',
        'Ahmedabad': 'Gujarat',
        'Pune': 'Maharashtra',
        'Lucknow': 'Uttar Pradesh',
        'Jaipur': 'Rajasthan',
        'Kanpur': 'Uttar Pradesh',
        'Patna': 'Bihar',
        'Bhopal': 'Madhya Pradesh',
        'Nagpur': 'Maharashtra',
        'Agra': 'Uttar Pradesh',
        'Varanasi': 'Uttar Pradesh',
        'Amritsar': 'Punjab',
        'Chandigarh': 'Chandigarh',
        'Visakhapatnam': 'Andhra Pradesh',
        'Thane': 'Maharashtra',
        'Indore': 'Madhya Pradesh',
        'Raipur': 'Chhattisgarh'
        # Add more as needed based on your dataset
    }
    df['state'] = df['city'].map(city_to_state)
    return df


def handle_missing_values(df):
    """Handle missing values in the dataset"""
    try:
        # Log initial missing values
        missing = df.isnull().sum()
        logger.info(f"Initial missing values:\n{missing}")
        
        # Fill numeric columns with median
        numeric_cols = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co', 'aqi']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        
        # Fill categorical columns with mode
        categorical_cols = ['city', 'state']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        # Log remaining missing values
        missing = df.isnull().sum()
        logger.info(f"Missing values after cleaning:\n{missing}")
        return df
    except Exception as e:
        logger.error(f"Error handling missing values: {str(e)}")
        return None

def standardize_datetime(df):
    try:
        df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        logger.info("Standardized datetime and extracted month/year")
        return df
    except Exception as e:
        logger.error(f"Error standardizing datetime: {str(e)}")
        return df


def standardize_units(df):
    """Standardize AQI and pollutant units"""
    try:
        # Ensure all pollutant values are in µg/m³
        for col in ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']:
            if col in df.columns:
                df[col] = df[col].clip(lower=0)  # Remove negative values
                df[col] = df[col].round(2)  # Round to 2 decimal places
        
        # Standardize AQI to 0-500 range
        if 'aqi' in df.columns:
            df['aqi'] = df['aqi'].clip(lower=0, upper=500)
            df['aqi'] = df['aqi'].round(0)
        
        logger.info("Standardized units for pollutants and AQI")
        return df
    except Exception as e:
        logger.error(f"Error standardizing units: {str(e)}")
        return None

def add_aqi_category(df):
    """Add AQI category based on CPCB standards"""
    try:
        def get_aqi_category(aqi):
            if aqi <= 50:
                return 'Good'
            elif aqi <= 100:
                return 'Satisfactory'
            elif aqi <= 200:
                return 'Moderate'
            elif aqi <= 300:
                return 'Poor'
            elif aqi <= 400:
                return 'Very Poor'
            else:
                return 'Severe'
        
        df['aqi_category'] = df['aqi'].apply(get_aqi_category)
        logger.info("Added AQI category column")
        return df
    except Exception as e:
        logger.error(f"Error adding AQI category: {str(e)}")
        return None

def preprocess_data(file_path="data/combined_aqi_data.csv"):
    """Main preprocessing function"""
    df = load_data(file_path)
    if df is None:
        return None

    df = handle_missing_values(df)
    if df is None:
        return None

    df = standardize_datetime(df)
    if df is None:
        return None

    df = standardize_units(df)
    if df is None:
        return None

    df = add_aqi_category(df)
    if df is None:     # 🔁 Ensure AQI category step didn't fail
        return None

    df = map_city_to_state(df)
    if df is None:     # 🔁 Safety check (in case city column is still missing)
        return None

    
    df = map_city_to_state(df)

    # Save preprocessed data
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/preprocessed_aqi_data.csv", index=False)
    logger.info("Preprocessed data saved to data/preprocessed_aqi_data.csv")
    return df

if __name__ == "__main__":
    preprocess_data()