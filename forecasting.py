import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_preprocessed_data(file_path="data/preprocessed_aqi_data.csv"):
    """Load preprocessed dataset"""
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Loaded preprocessed dataset with {len(df)} records")
        return df
    except Exception as e:
        logger.error(f"Error loading preprocessed data: {str(e)}")
        return None

def prepare_time_series(df, city, forecast_days=30):
    """Prepare time series data for a specific city"""
    try:
        city_data = df[df['city'] == city][['date', 'aqi']].copy()
        city_data['date'] = pd.to_datetime(city_data['date'])
        city_data = city_data.set_index('date').resample('D').mean().fillna(method='ffill')
        return city_data
    except Exception as e:
        logger.error(f"Error preparing time series for {city}: {str(e)}")
        return None

def arima_forecast(city_data, forecast_days=30):
    """ARIMA forecasting model"""
    try:
        model = ARIMA(city_data['aqi'], order=(5,1,0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=forecast_days)
        
        # Calculate performance metrics
        train_size = int(len(city_data) * 0.8)
        train, test = city_data[:train_size], city_data[train_size:]
        model_train = ARIMA(train['aqi'], order=(5,1,0)).fit()
        predictions = model_train.forecast(steps=len(test))
        
        rmse = np.sqrt(mean_squared_error(test['aqi'], predictions))
        mae = mean_absolute_error(test['aqi'], predictions)
        
        logger.info(f"ARIMA model for city - RMSE: {rmse:.2f}, MAE: {mae:.2f}")
        return forecast, {'rmse': rmse, 'mae': mae}
    except Exception as e:
        logger.error(f"Error in ARIMA forecasting: {str(e)}")
        return None, None

def prophet_forecast(city_data, forecast_days=30):
    """Prophet forecasting model"""
    try:
        prophet_df = city_data.reset_index().rename(columns={'date': 'ds', 'aqi': 'y'})
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
        model.fit(prophet_df)
        
        future = model.make_future_dataframe(periods=forecast_days)
        forecast = model.predict(future)
        
        # Calculate performance metrics
        train_size = int(len(prophet_df) * 0.8)
        train, test = prophet_df[:train_size], prophet_df[train_size:]
        model_train = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
        model_train.fit(train)
        future_test = model_train.make_future_dataframe(periods=len(test))
        predictions = model_train.predict(future_test)
        
        rmse = np.sqrt(mean_squared_error(test['y'], predictions['yhat'][-len(test):]))
        mae = mean_absolute_error(test['y'], predictions['yhat'][-len(test):])
        
        logger.info(f"Prophet model for city - RMSE: {rmse:.2f}, MAE: {mae:.2f}")
        return forecast['yhat'][-forecast_days:], {'rmse': rmse, 'mae': mae}
    except Exception as e:
        logger.error(f"Error in Prophet forecasting: {str(e)}")
        return None, None

def compare_models(df, city, forecast_days=30):
    """Compare ARIMA and Prophet models"""
    try:
        city_data = prepare_time_series(df, city, forecast_days)
        if city_data is None:
            return None
        
        arima_forecast, arima_metrics = arima_forecast(city_data, forecast_days)
        prophet_forecast, prophet_metrics = prophet_forecast(city_data, forecast_days)
        
        if arima_forecast is None or prophet_forecast is None:
            return None
        
        results = {
            'city': city,
            'arima_forecast': arima_forecast,
            'prophet_forecast': prophet_forecast,
            'arima_metrics': arima_metrics,
            'prophet_metrics': prophet_metrics
        }
        
        logger.info(f"Model comparison completed for {city}")
        os.makedirs("forecasts", exist_ok=True)
        pd.DataFrame(results).to_csv(f"forecasts/{city}_forecasts.csv", index=False)
        logger.info(f"Forecast results saved to forecasts/{city}_forecasts.csv")
        return results
    except Exception as e:
        logger.error(f"Error comparing models: {str(e)}")
        return None

def main():
    """Main forecasting function"""
    df = load_preprocessed_data()
    if df is None:
        return
    
    cities = ['Delhi', 'Mumbai', 'Kolkata', 'Chennai', 'Bangalore', 'Hyderabad']
    for city in cities:
        compare_models(df, city)

if __name__ == "__main__":
    main()