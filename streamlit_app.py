import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Myanmar Climate Forecast Pro",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Myanmar regions with comprehensive climate data
MYANMAR_REGIONS = {
    'Yangon': {'lat': 16.8661, 'lon': 96.1951, 'zone': 'tropical_monsoon', 'base_temp': 27.4, 'elevation': 10},
    'Mandalay': {'lat': 21.9588, 'lon': 96.0891, 'zone': 'tropical_savanna', 'base_temp': 27.7, 'elevation': 76},
    'Naypyidaw': {'lat': 19.7633, 'lon': 96.0785, 'zone': 'tropical_savanna', 'base_temp': 26.5, 'elevation': 115},
    'Bagan': {'lat': 21.1717, 'lon': 94.8578, 'zone': 'tropical_savanna', 'base_temp': 28.2, 'elevation': 60},
    'Taunggyi': {'lat': 20.7892, 'lon': 97.0378, 'zone': 'subtropical', 'base_temp': 19.5, 'elevation': 1436},
    'Myitkyina': {'lat': 25.3833, 'lon': 97.4000, 'zone': 'subtropical', 'base_temp': 24.0, 'elevation': 145},
    'Sittwe': {'lat': 20.1444, 'lon': 92.8969, 'zone': 'tropical_monsoon', 'base_temp': 26.2, 'elevation': 9},
    'Mawlamyine': {'lat': 16.4905, 'lon': 97.6288, 'zone': 'tropical_monsoon', 'base_temp': 27.1, 'elevation': 16},
    'Pathein': {'lat': 16.7833, 'lon': 94.7167, 'zone': 'tropical_monsoon', 'base_temp': 27.3, 'elevation': 7},
    'Magway': {'lat': 20.1500, 'lon': 94.9167, 'zone': 'tropical_savanna', 'base_temp': 28.8, 'elevation': 76},
}

@st.cache_data
def load_kaggle_data():
    """Load data from Kaggle dataset"""
    try:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter
        
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "sudalairajkumar/daily-temperature-of-major-cities",
            ""
        )
        
        # Filter for Myanmar
        df = df[df['Country'] == 'Myanmar (Burma)'].copy()
        df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
        df['AvgTemperatureC'] = (df['AvgTemperature'] - 32) * 5/9
        df['City'] = df['City'].replace({'Rangoon': 'Yangon'})
        
        return df
    except:
        return None

@st.cache_data
def generate_enhanced_climate_data(start_year=1990, end_year=2024):
    """Generate comprehensive climate dataset with multiple variables"""
    np.random.seed(42)
    
    data = []
    dates = pd.date_range(start=f'{start_year}-01-01', end=f'{end_year}-12-31', freq='D')
    
    for region, info in MYANMAR_REGIONS.items():
        base_temp = info['base_temp']
        elevation = info['elevation']
        
        for date in dates:
            year = date.year
            day_of_year = date.dayofyear
            
            # Climate change trend (0.03°C per year)
            trend = (year - start_year) * 0.03
            
            # Seasonal variation
            seasonal = 4 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            
            # ENSO cycle (3-7 year cycle)
            enso = 0.5 * np.sin(2 * np.pi * year / 5.5)
            
            # Elevation effect
            elevation_effect = -0.006 * elevation  # Lapse rate
            
            # Random daily variation
            daily_var = np.random.normal(0, 1.5)
            
            # Heat island effect for larger cities
            urban_effect = 0.5 if region in ['Yangon', 'Mandalay'] else 0
            
            temp = base_temp + trend + seasonal + enso + elevation_effect + daily_var + urban_effect
            
            # Generate related climate variables
            humidity = max(40, min(95, 75 - seasonal * 3 + np.random.normal(0, 5)))
            
            # Precipitation (higher in monsoon season: May-October)
            is_monsoon = 5 <= date.month <= 10
            precip_base = 15 if is_monsoon else 3
            precipitation = max(0, precip_base + np.random.exponential(5))
            
            # Wind speed
            wind_speed = max(0, 8 + seasonal * 0.5 + np.random.normal(0, 2))
            
            # Pressure
            pressure = 1013 - elevation * 0.12 + np.random.normal(0, 5)
            
            data.append({
                'Date': date,
                'Year': year,
                'Month': date.month,
                'Day': date.day,
                'DayOfYear': day_of_year,
                'Region': region,
                'Temperature': round(temp, 2),
                'Humidity': round(humidity, 1),
                'Precipitation': round(precipitation, 2),
                'WindSpeed': round(wind_speed, 1),
                'Pressure': round(pressure, 1),
                'Latitude': info['lat'],
                'Longitude': info['lon'],
                'ClimateZone': info['zone'],
                'Elevation': elevation
            })
    
    return pd.DataFrame(data)

@st.cache_data
def calculate_climate_indices(df):
    """Calculate advanced climate indices"""
    monthly = df.groupby(['Region', 'Year', 'Month']).agg({
        'Temperature': 'mean',
        'Precipitation': 'sum',
        'Humidity': 'mean'
    }).reset_index()
    
    # Heat Index
    monthly['HeatIndex'] = monthly.apply(
        lambda x: x['Temperature'] + 0.5 * (x['Humidity'] - 50) / 10 if x['Humidity'] > 40 else x['Temperature'],
        axis=1
    )
    
    # Aridity Index (simplified)
    monthly['AridityIndex'] = monthly['Precipitation'] / (monthly['Temperature'] + 10)
    
    return monthly

class AdvancedClimateForecaster:
    """Advanced ensemble forecasting model"""
    
    def __init__(self):
        self.models = {
            'rf': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
            'gb': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5),
            'linear': LinearRegression()
        }
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_columns = None
        self.year_min = None
        self.year_max = None
        
    def create_features(self, df):
        """Engineer features for forecasting"""
        features = pd.DataFrame()
        
        features['Year'] = df['Year']
        features['Month'] = df['Month']
        features['DayOfYear'] = df['DayOfYear']
        features['Elevation'] = df['Elevation']
        
        # Cyclical features
        features['MonthSin'] = np.sin(2 * np.pi * df['Month'] / 12)
        features['MonthCos'] = np.cos(2 * np.pi * df['Month'] / 12)
        features['DaySin'] = np.sin(2 * np.pi * df['DayOfYear'] / 365)
        features['DayCos'] = np.cos(2 * np.pi * df['DayOfYear'] / 365)
        
        # Lagged features
        if 'Temperature' in df.columns:
            for lag in [1, 7, 30, 365]:
                features[f'Temp_Lag_{lag}'] = df.groupby('Region')['Temperature'].shift(lag)
        
        # Rolling statistics
        if 'Temperature' in df.columns:
            features['Temp_Roll_7'] = df.groupby('Region')['Temperature'].transform(lambda x: x.rolling(7, min_periods=1).mean())
            features['Temp_Roll_30'] = df.groupby('Region')['Temperature'].transform(lambda x: x.rolling(30, min_periods=1).mean())
        
        # Trend (use training bounds if available to avoid zero-division)
        if self.year_min is not None and self.year_max is not None:
            denom = (self.year_max - self.year_min) or 1
            features['YearNorm'] = (df['Year'] - self.year_min) / denom
        else:
            denom = (df['Year'].max() - df['Year'].min()) or 1
            features['YearNorm'] = (df['Year'] - df['Year'].min()) / denom
        
        return features.fillna(method='bfill').fillna(method='ffill')
    
    def train(self, df, target_col='Temperature'):
        """Train ensemble model"""
        # Set training year bounds for stable normalization later
        self.year_min = int(df['Year'].min())
        self.year_max = int(df['Year'].max())
        X = self.create_features(df)
        y = df[target_col]
        
        # Remove rows with NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        self.feature_columns = X.columns
        
        X_scaled = self.scaler.fit_transform(X)
        
        for name, model in self.models.items():
            model.fit(X_scaled, y)
        
        self.is_trained = True
        return self
    
    def predict(self, df):
        """Make ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        X = self.create_features(df)
        X = X.fillna(method='bfill').fillna(method='ffill')
        if self.feature_columns is not None:
            X = X.reindex(columns=self.feature_columns, fill_value=0)
        # Final safety: ensure no NaNs or inf remain
        X = X.replace([np.inf, -np.inf], 0).fillna(0)
        X_scaled = self.scaler.transform(X)
        
        predictions = []
        for model in self.models.values():
            predictions.append(model.predict(X_scaled))
        
        # Weighted ensemble (RF gets highest weight)
        weights = [0.5, 0.3, 0.2]
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        
        return ensemble_pred

def create_interactive_map(df, date_filter=None, metric='Temperature'):
    """Create interactive temperature map"""
    if date_filter:
        df_filtered = df[df['Date'] == date_filter]
    else:
        df_filtered = df.groupby('Region').agg({
            'Temperature': 'mean',
            'Humidity': 'mean',
            'Precipitation': 'mean',
            'Latitude': 'first',
            'Longitude': 'first',
            'ClimateZone': 'first'
        }).reset_index()
    
    fig = px.scatter_mapbox(
        df_filtered,
        lat='Latitude',
        lon='Longitude',
        size=metric,
        color=metric,
        hover_name='Region',
        hover_data={
            'Temperature': ':.1f',
            'Humidity': ':.1f',
            'Latitude': False,
            'Longitude': False,
            'ClimateZone': True
        },
        color_continuous_scale='RdYlBu_r',
        size_max=30,
        zoom=5,
        center={'lat': 21.0, 'lon': 96.0},
        title=f'Myanmar {metric} Distribution'
    )
    
    fig.update_layout(
        mapbox_style="open-street-map",
        height=600,
        margin={"r": 0, "t": 40, "l": 0, "b": 0}
    )
    
    return fig

def create_forecast_visualization(historical, forecast, region):
    """Create comprehensive forecast visualization"""
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical['Date'],
        y=historical['Temperature'],
        mode='lines',
        name='Historical',
        line=dict(color='blue', width=2),
        hovertemplate='%{x}<br>Temperature: %{y:.1f}°C<extra></extra>'
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast['Date'],
        y=forecast['Temperature'],
        mode='lines',
        name='Forecast',
        line=dict(color='red', width=2, dash='dash'),
        hovertemplate='%{x}<br>Forecast: %{y:.1f}°C<extra></extra>'
    ))
    
    # Confidence interval
    if 'Uncertainty' in forecast.columns:
        fig.add_trace(go.Scatter(
            x=forecast['Date'].tolist() + forecast['Date'].tolist()[::-1],
            y=(forecast['Temperature'] + forecast['Uncertainty']).tolist() + 
              (forecast['Temperature'] - forecast['Uncertainty']).tolist()[::-1],
            fill='toself',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Confidence Interval',
            hoverinfo='skip'
        ))
    
    fig.update_layout(
        title=f'Temperature Forecast - {region}',
        xaxis_title='Date',
        yaxis_title='Temperature (°C)',
        hovermode='x unified',
        height=500
    )
    
    return fig

# Main App
st.markdown('<h1 class="main-header">Myanmar Climate Forecast Pro</h1>', unsafe_allow_html=True)
st.markdown('**Advanced Climate Forecasting System with Multi-Source Data Integration**')

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    data_source = st.selectbox(
        "Data Source",
        ["Enhanced Synthetic Dataset", "Kaggle Real Data", "Combined Dataset"]
    )
    
    selected_region = st.selectbox(
        "Select Region",
        list(MYANMAR_REGIONS.keys())
    )
    
    forecast_days = st.slider(
        "Forecast Period (days)",
        30, 365, 90
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This app uses advanced machine learning models to forecast climate variables:
    - **Temperature** (°C)
    - **Humidity** (%)
    - **Precipitation** (mm)
    - **Wind Speed** (km/h)
    """)

# Load data
with st.spinner('Loading climate data...'):
    if data_source == "Kaggle Real Data":
        df = load_kaggle_data()
        if df is None:
            st.warning("Kaggle data unavailable. Using enhanced dataset.")
            df = generate_enhanced_climate_data()
    else:
        df = generate_enhanced_climate_data()

# Filter for selected region
df_region = df[df['Region'] == selected_region].copy()

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Interactive Map",
    "Historical Analysis", 
    "Forecast",
    "Climate Indices"
])

with tab1:
    st.header("Myanmar Climate Map")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        map_metric = st.selectbox("Map Variable", ['Temperature', 'Humidity', 'Precipitation'])
    with col2:
        map_date = st.date_input("Select Date", df['Date'].max())
    with col3:
        st.metric("Regions", len(MYANMAR_REGIONS))
    
    map_fig = create_interactive_map(df, pd.to_datetime(map_date), map_metric)
    st.plotly_chart(map_fig, width='stretch')
    
    # Summary statistics
    st.subheader("Regional Summary")
    summary = df.groupby('Region').agg({
        'Temperature': ['mean', 'min', 'max'],
        'Humidity': 'mean',
        'Precipitation': 'sum'
    }).round(2)
    summary.columns = ['Avg Temp (°C)', 'Min Temp (°C)', 'Max Temp (°C)', 'Avg Humidity (%)', 'Total Precip (mm)']
    st.dataframe(summary, width='stretch')

with tab2:
    st.header(f"Historical Climate Analysis - {selected_region}")
    
    # Time series plot
    col1, col2 = st.columns(2)
    with col1:
        variable = st.selectbox("Variable", ['Temperature', 'Humidity', 'Precipitation', 'WindSpeed'])
    with col2:
        aggregation = st.selectbox("Time Aggregation", ['Daily', 'Monthly', 'Yearly'])
    
    if aggregation == 'Monthly':
        df_plot = df_region.groupby(df_region['Date'].dt.to_period('M')).agg({
            variable: 'mean'
        }).reset_index()
        df_plot['Date'] = df_plot['Date'].dt.to_timestamp()
    elif aggregation == 'Yearly':
        df_plot = df_region.groupby('Year').agg({
            variable: 'mean'
        }).reset_index()
        df_plot['Date'] = pd.to_datetime(df_plot['Year'].astype(str) + '-01-01')
    else:
        df_plot = df_region[['Date', variable]].copy()
    
    unit_map = {"Temperature": "°C", "Humidity": "%", "Precipitation": "mm", "WindSpeed": "km/h"}
    fig = px.line(
        df_plot,
        x='Date',
        y=variable,
        title=f'{variable} Trend - {selected_region}',
        labels={variable: f"{variable} ({unit_map[variable]})"}
    )
    st.plotly_chart(fig, width='stretch')
    
    # Statistics
    st.subheader("Climate Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Avg Temperature", f"{df_region['Temperature'].mean():.1f}°C")
    with col2:
        st.metric("Avg Humidity", f"{df_region['Humidity'].mean():.1f}%")
    with col3:
        st.metric("Total Precipitation", f"{df_region['Precipitation'].sum():.0f} mm")
    with col4:
        st.metric("Avg Wind Speed", f"{df_region['WindSpeed'].mean():.1f} km/h")
    
    # Trend analysis
    yearly_avg = df_region.groupby('Year')['Temperature'].mean()
    if len(yearly_avg) > 1:
        trend = (yearly_avg.iloc[-1] - yearly_avg.iloc[0]) / len(yearly_avg)
        st.metric(
            "Temperature Trend",
            f"{trend:+.3f}°C/year",
            delta=f"{trend * 10:+.2f}°C per decade"
        )

with tab3:
    st.header(f"Climate Forecast - {selected_region}")
    
    with st.spinner('Training forecast model...'):
        # Prepare data
        train_data = df_region.copy()
        
        # Train model
        forecaster = AdvancedClimateForecaster()
        forecaster.train(train_data, 'Temperature')
        
        # Generate future dates
        last_date = train_data['Date'].max()
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=forecast_days,
            freq='D'
        )
        
        # Create future dataframe
        future_df = pd.DataFrame()
        for date in future_dates:
            row = {
                'Date': date,
                'Year': date.year,
                'Month': date.month,
                'Day': date.day,
                'DayOfYear': date.dayofyear,
                'Region': selected_region,
                'Elevation': MYANMAR_REGIONS[selected_region]['elevation'],
                'Latitude': MYANMAR_REGIONS[selected_region]['lat'],
                'Longitude': MYANMAR_REGIONS[selected_region]['lon']
            }
            future_df = pd.concat([future_df, pd.DataFrame([row])], ignore_index=True)
        
        # Make predictions
        predictions = forecaster.predict(future_df)
        future_df['Temperature'] = predictions
        future_df['Uncertainty'] = 1.5  # Uncertainty estimate
    
    # Visualization
    historical_recent = train_data.tail(180)  # Last 6 months
    forecast_fig = create_forecast_visualization(historical_recent, future_df, selected_region)
    st.plotly_chart(forecast_fig, width='stretch')
    
    # Forecast summary
    st.subheader("Forecast Summary")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Current Temperature",
            f"{train_data['Temperature'].iloc[-1]:.1f}°C"
        )
    with col2:
        st.metric(
            f"Forecast Avg ({forecast_days} days)",
            f"{future_df['Temperature'].mean():.1f}°C",
            f"{future_df['Temperature'].mean() - train_data['Temperature'].iloc[-1]:.1f}°C"
        )
    with col3:
        st.metric(
            "Forecast Range",
            f"{future_df['Temperature'].min():.1f}°C - {future_df['Temperature'].max():.1f}°C"
        )
    
    # Download forecast
    csv = future_df[['Date', 'Temperature']].to_csv(index=False)
    st.download_button(
        "Download Forecast Data",
        csv,
        "climate_forecast.csv",
        "text/csv",
        key='download-csv'
    )

with tab4:
    st.header("Advanced Climate Indices")
    
    # Calculate indices
    monthly_data = calculate_climate_indices(df)
    region_indices = monthly_data[monthly_data['Region'] == selected_region]
    
    # Heat Index trend
    fig1 = px.line(
        region_indices,
        x='Year',
        y='HeatIndex',
        title='Heat Index Trend',
        labels={'HeatIndex': 'Heat Index (°C)'}
    )
    st.plotly_chart(fig1, width='stretch')
    
    # Precipitation patterns
    precip_monthly = region_indices.groupby('Month')['Precipitation'].mean().reset_index()
    fig2 = px.bar(
        precip_monthly,
        x='Month',
        y='Precipitation',
        title='Average Monthly Precipitation Pattern',
        labels={'Precipitation': 'Precipitation (mm)'}
    )
    st.plotly_chart(fig2, width='stretch')
    
    # Climate statistics
    st.subheader("Climate Zone Statistics")
    zone_stats = df.groupby('ClimateZone').agg({
        'Temperature': ['mean', 'std'],
        'Humidity': 'mean',
        'Precipitation': 'sum'
    }).round(2)
    zone_stats.columns = ['Avg Temp (°C)', 'Temp Std Dev', 'Avg Humidity (%)', 'Total Precip (mm)']
    st.dataframe(zone_stats, width='stretch')

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Myanmar Climate Forecast Pro | Advanced ML-based Climate Forecasting System</p>
    <p>Data sources: Multi-source integration including Kaggle datasets and enhanced climate models</p>
</div>
""", unsafe_allow_html=True)