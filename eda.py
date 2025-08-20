import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import geopandas as gpd
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_preprocessed_data(file_path="data/preprocessed_aqi_data.csv"):
    """Load and standardize preprocessed dataset"""
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.lower().str.strip()  # ✅ Normalize column names

        logger.info(f"Loaded preprocessed dataset with {len(df)} records")

        # Rename columns to match expected format
        rename_map = {
            'City': 'city',
            'date': 'date',
            'PM2.5': 'pm25',
            'PM10': 'pm10',
            'NO2': 'no2',
            'SO2': 'so2',
            'O3': 'o3',
            'CO': 'co',
            'AQI': 'aqi'
        }
        df.rename(columns={c: rename_map.get(c, c) for c in df.columns}, inplace=True)

        # Ensure datetime parsing
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month

        return df
    except Exception as e:
        logger.error(f"Error loading preprocessed data: {str(e)}")
        return None

def aqi_trends_over_time(df, cities):
    """Plot AQI trends for selected cities"""
    try:
        fig = go.Figure()
        for city in cities:
            if 'city' not in df.columns or 'date' not in df.columns:
                logger.error("Missing required columns for AQI trends.")
                return None
            city_data = df[df['city'] == city].groupby('date')['aqi'].mean().reset_index()
            fig.add_trace(go.Scatter(
                x=city_data['date'],
                y=city_data['aqi'],
                mode='lines',
                name=city,
                line=dict(width=2)
            ))

        fig.update_layout(
            title='AQI Trends Over Time',
            xaxis_title='date',
            yaxis_title='AQI',
            template='plotly_white',
            hovermode='x unified'
        )
        fig.write_html("visualizations/aqi_trends.html")
        logger.info("AQI trends plot saved to visualizations/aqi_trends.html")
        return fig
    except Exception as e:
        logger.error(f"Error plotting AQI trends: {str(e)}")
        return None

def compare_metro_nonmetro(df):
    """Compare AQI between metro and non-metro cities"""
    try:
        metro_cities = ['Delhi', 'Mumbai', 'Kolkata', 'Chennai', 'Bangalore', 'Hyderabad']
        if 'city' not in df.columns:
            logger.error("Missing 'city' column for metro comparison.")
            return None
        df['metro_status'] = df['city'].apply(lambda x: 'Metro' if x in metro_cities else 'Non-Metro')

        fig = px.box(
            df,
            x='metro_status',
            y='aqi',
            color='metro_status',
            title='AQI Distribution: Metro vs Non-Metro Cities'
        )
        fig.update_layout(
            template='plotly_white',
            xaxis_title='City Type',
            yaxis_title='AQI'
        )
        fig.write_html("visualizations/metro_nonmetro_comparison.html")
        logger.info("Metro vs Non-Metro comparison plot saved")
        return fig
    except Exception as e:
        logger.error(f"Error plotting metro vs non-metro comparison: {str(e)}")
        return None

def seasonal_patterns(df):
    """Analyze seasonal AQI patterns"""
    try:
        if 'month' not in df.columns or 'year' not in df.columns:
            logger.error("Missing 'month' or 'year' column for seasonal patterns.")
            return None
        df['season'] = df['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Summer', 4: 'Summer', 5: 'Summer',
            6: 'Monsoon', 7: 'Monsoon', 8: 'Monsoon',
            9: 'Post-Monsoon', 10: 'Post-Monsoon', 11: 'Post-Monsoon'
        })

        pivot = df.pivot_table(values='aqi', index='month', columns='year', aggfunc='mean')
        fig = px.imshow(
            pivot,
            labels=dict(x="Year", y="Month", color="AQI"),
            title='Seasonal AQI Patterns'
        )
        fig.update_layout(template='plotly_white')
        fig.write_html("visualizations/seasonal_patterns.html")
        logger.info("Seasonal patterns heatmap saved")
        return fig
    except Exception as e:
        logger.error(f"Error plotting seasonal patterns: {str(e)}")
        return None

def pollutant_correlation(df):
    """Analyze correlation between AQI and pollutants"""
    try:
        corr_cols = ['aqi', 'pm25', 'pm10', 'no2', 'so2', 'o3', 'co']
        for col in corr_cols:
            if col not in df.columns:
                logger.error(f"Missing column {col} for correlation matrix.")
                return None

        corr_matrix = df[corr_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        plt.title('Correlation Between AQI and Pollutants')
        plt.tight_layout()
        plt.savefig("visualizations/pollutant_correlation.png")
        plt.close()
        logger.info("Pollutant correlation heatmap saved")
        return corr_matrix
    except Exception as e:
        logger.error(f"Error plotting pollutant correlation: {str(e)}")
        return None

def geographical_visualization(df):
    """Create geographical map of AQI levels"""
    try:
        shapefile_path = "data/india_shapefile/india_states.shp"
        if not os.path.exists(shapefile_path):
            logger.warning("Shapefile not found. Skipping geographical visualization.")
            return None

        india = gpd.read_file("data/india_shapefile/india_states.shp")
        print(india.columns) 


        if 'state' not in df.columns:
            logger.error("Missing 'state' column for geographical visualization.")
            return None

        state_aqi = df.groupby('state')['aqi'].mean().reset_index()
        india = india.merge(state_aqi, left_on='NAME_1', right_on='state', how='left')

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
        fig.write_html("visualizations/aqi_map.html")
        logger.info("Geographical AQI map saved")
        return fig
    except Exception as e:
        logger.error(f"Error plotting geographical visualization: {str(e)}")
        return None

def main():
    """Main EDA function"""
    os.makedirs("visualizations", exist_ok=True)
    df = load_preprocessed_data()
    if df is None:
        return

    major_cities = ['Delhi', 'Mumbai', 'Kolkata', 'Chennai', 'Bangalore', 'Hyderabad']
    aqi_trends_over_time(df, major_cities)
    compare_metro_nonmetro(df)
    seasonal_patterns(df)
    pollutant_correlation(df)
    geographical_visualization(df)

if __name__ == "__main__":
    main()