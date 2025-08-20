import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import geopandas as gpd
import os
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(file_path="data/preprocessed_aqi_data.csv"):
    """Load preprocessed dataset"""
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Loaded dataset with {len(df)} records")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        return None

def plot_aqi_trend(df, city):
    """Plot AQI trend for selected city"""
    city_data = df[df['city'] == city].groupby('date')['aqi'].mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=city_data['date'],
        y=city_data['aqi'],
        mode='lines',
        name=city,
        line=dict(color='#1E3A8A', width=2)
    ))
    fig.update_layout(
        title=f'AQI Trend for {city}',
        xaxis_title='date',
        yaxis_title='AQI',
        template='plotly_white'
    )
    return fig

def plot_forecast(city):
    """Plot forecast results"""
    try:
        forecast_file = f"forecasts/{city}_forecasts.csv"
        if not os.path.exists(forecast_file):
            return None
        
        df = pd.read_csv(forecast_file)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=df['arima_forecast'],
            name='ARIMA Forecast',
            line=dict(color='#1E3A8A', width=2)
        ))
        fig.add_trace(go.Scatter(
            y=df['prophet_forecast'],
            name='Prophet Forecast',
            line=dict(color='#EF4444', width=2)
        ))
        fig.update_layout(
            title=f'AQI Forecast for {city}',
            xaxis_title='Days',
            yaxis_title='AQI',
            template='plotly_white'
        )
        return fig
    except Exception as e:
        logger.error(f"Error plotting forecast: {str(e)}")
        return None

def plot_aqi_map(df):
    """Create geographical AQI map"""
    try:
        india = gpd.read_file("data/india_shapefile/india_states.shp")
        state_aqi = df.groupby('state')['aqi'].mean().reset_index()
        india = india.merge(state_aqi, left_on='ST_NM', right_on='state', how='left')
        
        fig = px.choropleth(
            india,
            geojson=india.__geo_interface__,
            locations='state',
            color='aqi',
            color_continuous_scale='Reds',
            title='Average AQI Across Indian States'
        )
        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(template='plotly_white')
        return fig
    except Exception as e:
        logger.error(f"Error plotting AQI map: {str(e)}")
        return None

def main():
    """Main dashboard function"""
    st.set_page_config(page_title="AQI Analysis Dashboard", layout="wide")
    
    # Custom CSS for styling
    st.markdown("""
    <style>
    .main { background-color: #E0F2FE; }
    .stButton>button { background-color: #1E3A8A; color: white; }
    .stSelectbox { background-color: white; border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("Air Quality Index (AQI) Analysis & Forecasting")
    
    df = load_data()
    if df is None:
        st.error("Failed to load data")
        return
    
    # City selection
    cities = df['city'].unique()
    selected_city = st.selectbox("Select City", cities)
    
    # AQI Trend
    st.subheader(f"AQI Trend for {selected_city}")
    trend_fig = plot_aqi_trend(df, selected_city)
    st.plotly_chart(trend_fig, use_container_width=True)
    
    # AQI Forecast
    st.subheader(f"AQI Forecast for {selected_city}")
    forecast_fig = plot_forecast(selected_city)
    if forecast_fig:
        st.plotly_chart(forecast_fig, use_container_width=True)
    else:
        st.warning("Forecast data not available for this city")
    
    # AQI Map
    st.subheader("AQI Across India")
    map_fig = plot_aqi_map(df)
    if map_fig:
        st.plotly_chart(map_fig, use_container_width=True)
    
    # Model Performance
    st.subheader("Model Performance")
    forecast_file = f"forecasts/{selected_city}_forecasts.csv"
    if os.path.exists(forecast_file):
        df_forecast = pd.read_csv(forecast_file)
        st.write("ARIMA Metrics:", df_forecast['arima_metrics'][0])
        st.write("Prophet Metrics:", df_forecast['prophet_metrics'][0])

if __name__ == "__main__":
    main()