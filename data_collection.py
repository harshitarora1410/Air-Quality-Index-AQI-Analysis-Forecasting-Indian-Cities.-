import pandas as pd
import requests
import os
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_kaggle_dataset():
    """Fetch AQI dataset from Kaggle (2015-2024)"""
    try:
        # Note: Kaggle dataset download requires authentication; using sample CSV for now
        # In production, use Kaggle API with proper credentials
        url = "https://www.kaggle.com/datasets/shenbagaraman/india-air-quality-data/download"
        logger.info("Fetching Kaggle dataset (placeholder URL)")
        # For this example, assume dataset is downloaded locally
        data_path = "data/india_air_quality_2015_2024.csv"
        if not os.path.exists(data_path):
            logger.error("Dataset not found. Please download from Kaggle and place in data/ folder")
            return None
        df = pd.read_csv(data_path)
        logger.info(f"Successfully loaded Kaggle dataset with {len(df)} records")
        return df
    except Exception as e:
        logger.error(f"Error fetching Kaggle dataset: {str(e)}")
        return None

def fetch_cpcb_data():
    """Fetch real-time AQI data from CPCB API"""
    try:
        url = "https://app.cpcbccr.com/AQI_India"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            # Parse JSON or scrape data as per CPCB API structure
            data = response.json()  # Adjust based on actual API response
            df = pd.DataFrame(data)
            logger.info(f"Successfully fetched CPCB data with {len(df)} records")
            return df
        else:
            logger.error(f"CPCB API request failed with status {response.status_code}")
            return None
    except Exception as e:
        logger.error(f"Error fetching CPCB data: {str(e)}")
        return None

def combine_datasets(kaggle_df, cpcb_df):
    """Combine Kaggle and CPCB datasets"""
    try:
        if kaggle_df is None and cpcb_df is None:
            logger.error("Both datasets are empty")
            return None
        elif kaggle_df is None:
            return cpcb_df
        elif cpcb_df is None:
            return kaggle_df
        
        # Standardize column names
        kaggle_df = kaggle_df.rename(columns={
            'PM2.5': 'pm25', 'PM10': 'pm10', 'NO2': 'no2', 
            'SO2': 'so2', 'O3': 'o3', 'CO': 'co', 'AQI': 'aqi'
        })
        cpcb_df = cpcb_df.rename(columns={
            'PM2.5': 'pm25', 'PM10': 'pm10', 'NO2': 'no2', 
            'SO2': 'so2', 'O3': 'o3', 'CO': 'co', 'AQI': 'aqi'
        })
        
        # Combine datasets
        combined_df = pd.concat([kaggle_df, cpcb_df], ignore_index=True)
        logger.info(f"Combined dataset size: {len(combined_df)} records")
        return combined_df
    except Exception as e:
        logger.error(f"Error combining datasets: {str(e)}")
        return None

def save_dataset(df, filename="combined_aqi_data.csv"):
    """Save combined dataset to CSV"""
    try:
        os.makedirs("data", exist_ok=True)
        df.to_csv(f"data/{filename}", index=False)
        logger.info(f"Dataset saved to data/{filename}")
    except Exception as e:
        logger.error(f"Error saving dataset: {str(e)}")

def main():
    """Main function to fetch and combine datasets"""
    kaggle_df = fetch_kaggle_dataset()
    cpcb_df = fetch_cpcb_data()
    combined_df = combine_datasets(kaggle_df, cpcb_df)
    if combined_df is not None:
        save_dataset(combined_df)
    return combined_df

if __name__ == "__main__":
    main()