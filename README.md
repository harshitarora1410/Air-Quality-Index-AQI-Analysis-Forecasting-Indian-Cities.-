# Air Quality Index (AQI) Analysis & Forecasting

A comprehensive project for analyzing and forecasting Air Quality Index (AQI) in Indian cities using publicly available datasets.

## Project Structure
- `data_collection.py`: Fetches and combines AQI data from Kaggle and CPCB
- `data_preprocessing.py`: Cleans and standardizes the dataset
- `eda.py`: Performs exploratory data analysis with visualizations
- `forecasting.py`: Implements ARIMA and Prophet forecasting models
- `dashboard.py`: Creates an interactive Streamlit dashboard
- `data/`: Stores raw and preprocessed datasets
- `visualizations/`: Stores EDA plots
- `forecasts/`: Stores forecasting results

## Installation
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd aqi-analysis
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download India shapefile for geographical visualization:
   - Place in `data/india_shapefile/`
   - Source: https://www.diva-gis.org/gdata

## Usage
1. Data Collection:
   ```bash
   python data_collection.py
   ```

2. Data Preprocessing:
   ```bash
   python data_preprocessing.py
   ```

3. Exploratory Data Analysis:
   ```bash
   python eda.py
   ```

4. Forecasting:
   ```bash
   python forecasting.py
   ```

5. Run Dashboard:
   ```bash
   streamlit run dashboard.py
   ```

## Methodology
1. **Data Collection**: Combines historical data (2015-2024) from Kaggle and real-time CPCB data
2. **Preprocessing**: Handles missing values, standardizes datetime and units, adds AQI categories
3. **EDA**:
   - AQI trends for major cities
   - Metro vs non-metro comparison
   - Seasonal patterns via heatmap
   - Pollutant correlations
   - Geographical visualization
4. **Forecasting**:
   - ARIMA: Statistical time series model
   - Prophet: Machine learning model with seasonality
   - Performance metrics: RMSE, MAE
5. **Dashboard**: Interactive Streamlit app for city selection, trends, forecasts, and maps

## Findings
- Northern India has higher AQI levels than southern India
- PM2.5 and PM10 show strong correlation with AQI
- Seasonal peaks observed in winter months
- Metro cities generally have higher AQI than non-metro cities

## Suggestions for Improvement
1. Incorporate real-time API data from OpenAQ
2. Use ensemble methods combining ARIMA and Prophet
3. Add more features (weather, traffic) for better predictions
4. Implement cross-validation for robust model evaluation
5. Add real-time alerts for severe AQI levels

## Requirements
See `requirements.txt` for Python package dependencies.

## Notes
- Ensure Kaggle dataset is downloaded and placed in `data/` folder
- CPCB API access may require authentication
- Geographical visualization requires India shapefile