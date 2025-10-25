#!/usr/bin/env python3
"""
Chronos-2 Time Series Forecasting - Streamlit Dashboard
Beautiful interactive dashboard for time series forecasting
"""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# Try to import Chronos
try:
    from chronos import BaseChronosPipeline
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    st.warning("⚠️ Chronos not installed. Running in demo mode.")


# Page configuration
st.set_page_config(
    page_title="Chronos-2 Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load Chronos-2 model (cached)"""
    if not CHRONOS_AVAILABLE:
        return None, "Demo mode: Chronos not installed"

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with st.spinner(f"Loading Chronos-2 model on {device}..."):
            pipeline = BaseChronosPipeline.from_pretrained(
                "s3://autogluon/chronos-2",
                device_map=device
            )
        return pipeline, f"Model loaded on {device}"
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


def get_sample_datasets():
    """Get sample datasets"""
    return {
        "US Population (1900-2024)": pd.DataFrame({
            "Year": list(range(1900, 2025)),
            "Value": [76094000 + i * 2100000 + np.random.normal(0, 500000)
                     for i in range(125)]
        }),
        "US CO2 Emissions (1949-2023)": pd.DataFrame({
            "Year": list(range(1949, 2024)),
            "Value": [2206 + i * 45 + np.random.normal(0, 200)
                     for i in range(75)]
        }),
        "Monthly Sales (Synthetic)": pd.DataFrame({
            "Month": pd.date_range("2010-01", periods=168, freq="M"),
            "Value": [100000 + i * 5000 + 20000 * np.sin(i * 0.5)
                     for i in range(168)]
        })
    }


def generate_forecast(pipeline, data, context_length, prediction_length):
    """Generate forecast with Chronos-2"""

    # Extract values
    values = data.iloc[-context_length:, 1].values

    if pipeline is None:
        # Demo mode forecast
        recent_trend = np.mean(np.diff(values[-10:]))
        last_value = values[-1]
        mean_forecast = last_value + np.arange(1, prediction_length + 1) * recent_trend
        mean_forecast += np.random.normal(0, np.std(values) * 0.1, prediction_length)

        quantile_forecasts = {
            0.05: mean_forecast - np.std(values) * 1.0,
            0.1: mean_forecast - np.std(values) * 0.8,
            0.25: mean_forecast - np.std(values) * 0.4,
            0.5: mean_forecast,
            0.75: mean_forecast + np.std(values) * 0.4,
            0.9: mean_forecast + np.std(values) * 0.8,
            0.95: mean_forecast + np.std(values) * 1.0,
        }

        return mean_forecast, quantile_forecasts

    # Real forecast with Chronos-2
    context_tensor = torch.tensor(values, dtype=torch.float32)
    mean = context_tensor.mean()
    std = context_tensor.std()
    context_normalized = (context_tensor - mean) / std
    context_normalized = context_normalized.unsqueeze(0).unsqueeze(0)

    quantile_levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    quantiles, mean_pred = pipeline.predict_quantiles(
        context_normalized,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels
    )

    # Denormalize
    mean_forecast = mean_pred[0][0].numpy() * std.numpy() + mean.numpy()
    quantile_forecasts = {}
    for i, q in enumerate(quantile_levels):
        quantile_forecasts[q] = quantiles[0][0, :, i].numpy() * std.numpy() + mean.numpy()

    return mean_forecast, quantile_forecasts


def create_forecast_plot(historical_df, forecast, quantiles, context_length):
    """Create interactive Plotly forecast visualization"""

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        subplot_titles=("Time Series Forecast", "Forecast Distribution"),
        vertical_spacing=0.15
    )

    # Historical data
    dates = historical_df.iloc[:, 0].values
    values = historical_df.iloc[:, 1].values

    # Context window
    context_dates = dates[-context_length:]
    context_values = values[-context_length:]

    # Generate future dates
    if isinstance(dates[0], (int, float)):
        future_dates = np.arange(dates[-1] + 1, dates[-1] + len(forecast) + 1)
    else:
        last_date = pd.to_datetime(dates[-1])
        freq = pd.infer_freq(dates[-context_length:])
        future_dates = pd.date_range(last_date, periods=len(forecast)+1, freq=freq)[1:]

    # Plot historical
    fig.add_trace(
        go.Scatter(
            x=context_dates,
            y=context_values,
            mode='lines+markers',
            name='Historical',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ),
        row=1, col=1
    )

    # Plot forecast
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=forecast,
            mode='lines+markers',
            name='Forecast (Median)',
            line=dict(color='red', width=2, dash='dash'),
            marker=dict(size=8, symbol='diamond')
        ),
        row=1, col=1
    )

    # Add uncertainty bands
    # 90% CI
    fig.add_trace(
        go.Scatter(
            x=list(future_dates) + list(future_dates)[::-1],
            y=list(quantiles[0.05]) + list(quantiles[0.95])[::-1],
            fill='toself',
            fillcolor='rgba(255,0,0,0.1)',
            line=dict(color='rgba(255,0,0,0)'),
            name='90% CI',
            showlegend=True
        ),
        row=1, col=1
    )

    # 80% CI
    fig.add_trace(
        go.Scatter(
            x=list(future_dates) + list(future_dates)[::-1],
            y=list(quantiles[0.1]) + list(quantiles[0.9])[::-1],
            fill='toself',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(color='rgba(255,0,0,0)'),
            name='80% CI',
            showlegend=True
        ),
        row=1, col=1
    )

    # 50% CI
    fig.add_trace(
        go.Scatter(
            x=list(future_dates) + list(future_dates)[::-1],
            y=list(quantiles[0.25]) + list(quantiles[0.75])[::-1],
            fill='toself',
            fillcolor='rgba(255,0,0,0.3)',
            line=dict(color='rgba(255,0,0,0)'),
            name='50% CI',
            showlegend=True
        ),
        row=1, col=1
    )

    # Violin plot for forecast distribution
    for i, step in enumerate([1, len(forecast)//2, len(forecast)]):
        if step <= len(forecast):
            values_at_step = [
                quantiles[q][step-1] for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
            ]
            fig.add_trace(
                go.Violin(
                    y=values_at_step,
                    name=f'Step {step}',
                    box_visible=True,
                    meanline_visible=True
                ),
                row=2, col=1
            )

    fig.update_layout(
        height=800,
        showlegend=True,
        title_text="Chronos-2 Forecast with Uncertainty Quantification",
        title_font_size=20
    )

    fig.update_xaxes(title_text="Time", row=1, col=1)
    fig.update_yaxes(title_text="Value", row=1, col=1)
    fig.update_xaxes(title_text="Forecast Step", row=2, col=1)
    fig.update_yaxes(title_text="Forecasted Value", row=2, col=1)

    return fig


def main():
    """Main Streamlit app"""

    # Header
    st.markdown('<div class="main-header">📈 Chronos-2 Forecasting Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Zero-Shot Time Series Forecasting with Uncertainty Quantification</div>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100.png?text=Chronos-2", use_column_width=True)

        st.markdown("### 🔧 Configuration")

        # Data source
        data_source = st.radio(
            "Data Source",
            ["Sample Dataset", "Upload CSV"]
        )

        if data_source == "Sample Dataset":
            datasets = get_sample_datasets()
            dataset_name = st.selectbox("Select Dataset", list(datasets.keys()))
            data = datasets[dataset_name]
        else:
            uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
            if uploaded_file is not None:
                data = pd.read_csv(uploaded_file)
            else:
                st.info("Please upload a CSV file with columns: Date, Value")
                st.stop()

        st.markdown("### 📊 Forecast Parameters")

        context_length = st.slider(
            "Context Length",
            min_value=10,
            max_value=min(200, len(data)),
            value=min(50, len(data)),
            help="Number of historical points to use for forecasting"
        )

        prediction_length = st.slider(
            "Prediction Length",
            min_value=1,
            max_value=100,
            value=10,
            help="Number of future points to forecast"
        )

        st.markdown("### 🎨 Visualization")

        show_data = st.checkbox("Show Data Table", value=False)
        show_stats = st.checkbox("Show Statistics", value=True)

        st.markdown("---")

        if st.button("🚀 Generate Forecast", use_container_width=True, type="primary"):
            st.session_state.run_forecast = True

        st.markdown("---")

        st.markdown("### ℹ️ About")
        st.markdown("""
        **Chronos-2** is a transformer-based time series forecasting model
        from Amazon Science.

        **Features:**
        - Zero-shot forecasting
        - Uncertainty quantification
        - Handles any time series

        [GitHub](https://github.com/amazon-science/chronos-forecasting)
        """)

    # Main content
    if 'run_forecast' not in st.session_state:
        st.info("👈 Configure your forecast parameters in the sidebar and click 'Generate Forecast'")
        st.stop()

    # Load model
    pipeline, status = load_model()

    if "error" in status.lower():
        st.error(status)
        st.stop()
    else:
        st.success(f"✅ {status}")

    # Show data
    if show_data:
        with st.expander("📄 Data Preview", expanded=False):
            st.dataframe(data, use_container_width=True)

    # Show statistics
    if show_stats:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Data Points", len(data))
        with col2:
            st.metric("Context Used", context_length)
        with col3:
            st.metric("Forecast Steps", prediction_length)
        with col4:
            st.metric("Latest Value", f"{data.iloc[-1, 1]:,.0f}")

    # Generate forecast
    with st.spinner("Generating forecast..."):
        forecast, quantiles = generate_forecast(
            pipeline, data, context_length, prediction_length
        )

    # Display results
    tab1, tab2, tab3 = st.tabs(["📊 Visualization", "📈 Forecast Table", "📉 Analysis"])

    with tab1:
        fig = create_forecast_plot(data, forecast, quantiles, context_length)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        forecast_df = pd.DataFrame({
            "Step": range(1, prediction_length + 1),
            "Median": forecast,
            "5th %ile": quantiles[0.05],
            "25th %ile": quantiles[0.25],
            "75th %ile": quantiles[0.75],
            "95th %ile": quantiles[0.95]
        })
        st.dataframe(forecast_df, use_container_width=True)

        # Download button
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            "📥 Download Forecast CSV",
            csv,
            "forecast.csv",
            "text/csv",
            use_container_width=True
        )

    with tab3:
        st.markdown("### 📊 Forecast Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Trend")
            trend = "Increasing" if forecast[-1] > forecast[0] else "Decreasing"
            change = ((forecast[-1] - forecast[0]) / forecast[0]) * 100
            st.metric("Overall Trend", trend, f"{change:+.2f}%")

        with col2:
            st.markdown("#### Uncertainty")
            avg_uncertainty = np.mean(quantiles[0.95] - quantiles[0.05])
            st.metric("Average Uncertainty Range", f"{avg_uncertainty:,.0f}")

        st.markdown("#### Forecast Summary")
        st.write(f"- **Current Value:** {data.iloc[-1, 1]:,.0f}")
        st.write(f"- **Short-term Forecast (Step 1):** {forecast[0]:,.0f}")
        st.write(f"- **Long-term Forecast (Step {prediction_length}):** {forecast[-1]:,.0f}")
        st.write(f"- **Expected Change:** {forecast[-1] - data.iloc[-1, 1]:+,.0f} ({((forecast[-1] - data.iloc[-1, 1])/data.iloc[-1, 1]*100):+.2f}%)")


if __name__ == "__main__":
    main()
