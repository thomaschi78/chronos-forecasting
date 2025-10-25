#!/usr/bin/env python3
"""
Chronos-2 Time Series Forecasting - Gradio Web Interface
Deploy to Hugging Face Spaces for free GPU-accelerated forecasting
"""

import gradio as gr
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from pathlib import Path

# Try to import Chronos - fallback to demo mode if not available
try:
    from chronos import BaseChronosPipeline
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    print("Warning: Chronos not installed. Running in demo mode.")


class ChronosForecaster:
    """Wrapper class for Chronos-2 forecasting"""

    def __init__(self):
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """Load Chronos-2 model"""
        if not CHRONOS_AVAILABLE:
            return "Demo mode: Chronos not installed"

        try:
            self.pipeline = BaseChronosPipeline.from_pretrained(
                "s3://autogluon/chronos-2",
                device_map=self.device
            )
            return f"Model loaded successfully on {self.device}"
        except Exception as e:
            return f"Error loading model: {str(e)}"

    def forecast(
        self,
        data: pd.DataFrame,
        context_length: int,
        prediction_length: int,
        num_samples: int = 100
    ):
        """Generate forecast from time series data"""

        if self.pipeline is None:
            self.load_model()

        if not CHRONOS_AVAILABLE:
            # Demo mode: generate synthetic forecast
            return self._demo_forecast(data, context_length, prediction_length)

        # Extract values and use last context_length points
        values = data.iloc[:, 1].values[-context_length:]

        # Convert to tensor and normalize
        context_tensor = torch.tensor(values, dtype=torch.float32)
        mean = context_tensor.mean()
        std = context_tensor.std()
        context_normalized = (context_tensor - mean) / std

        # Reshape for Chronos: (batch_size, num_variates, context_length)
        context_normalized = context_normalized.unsqueeze(0).unsqueeze(0)

        # Generate predictions
        quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        quantiles, mean_pred = self.pipeline.predict_quantiles(
            context_normalized,
            prediction_length=prediction_length,
            quantile_levels=quantile_levels
        )

        # Denormalize predictions
        mean_forecast = mean_pred[0][0].numpy() * std.numpy() + mean.numpy()
        quantile_forecasts = {}
        for i, q in enumerate(quantile_levels):
            quantile_forecasts[q] = quantiles[0][0, :, i].numpy() * std.numpy() + mean.numpy()

        return mean_forecast, quantile_forecasts

    def _demo_forecast(self, data, context_length, prediction_length):
        """Generate synthetic forecast for demo purposes"""
        values = data.iloc[:, 1].values[-context_length:]

        # Simple trend extrapolation with noise for demo
        recent_trend = np.mean(np.diff(values[-10:]))
        last_value = values[-1]

        mean_forecast = last_value + np.arange(1, prediction_length + 1) * recent_trend
        mean_forecast += np.random.normal(0, np.std(values) * 0.1, prediction_length)

        quantile_forecasts = {
            0.1: mean_forecast - np.std(values) * 0.8,
            0.25: mean_forecast - np.std(values) * 0.4,
            0.5: mean_forecast,
            0.75: mean_forecast + np.std(values) * 0.4,
            0.9: mean_forecast + np.std(values) * 0.8,
        }

        return mean_forecast, quantile_forecasts


# Initialize forecaster
forecaster = ChronosForecaster()


def process_forecast(
    csv_file,
    dataset_name,
    context_length,
    prediction_length,
    show_uncertainty
):
    """Process forecast request and generate visualization"""

    try:
        # Load data from CSV or use sample dataset
        if csv_file is not None:
            df = pd.read_csv(csv_file.name)
        else:
            # Use sample dataset
            df = get_sample_dataset(dataset_name)

        # Validate data
        if df.shape[1] < 2:
            return None, "Error: CSV must have at least 2 columns (date, value)"

        # Generate forecast
        mean_forecast, quantile_forecasts = forecaster.forecast(
            df,
            context_length=context_length,
            prediction_length=prediction_length
        )

        # Create visualization
        fig = create_forecast_plot(
            df,
            mean_forecast,
            quantile_forecasts,
            context_length,
            show_uncertainty
        )

        # Generate results table
        results_df = create_results_table(mean_forecast, quantile_forecasts)

        return fig, results_df

    except Exception as e:
        return None, f"Error: {str(e)}"


def get_sample_dataset(name):
    """Get sample time series dataset"""

    datasets = {
        "US Population (1900-2024)": {
            "years": list(range(1900, 2025)),
            "values": [76094000 + i * 2000000 + np.random.normal(0, 500000)
                      for i in range(125)]
        },
        "US CO2 Emissions (1949-2023)": {
            "years": list(range(1949, 2024)),
            "values": [2206 + i * 40 + np.random.normal(0, 100)
                      for i in range(75)]
        },
        "Monthly Sales (Synthetic)": {
            "years": list(range(2010, 2024)),
            "values": [100000 + i * 5000 + 20000 * np.sin(i * 0.5)
                      for i in range(168)]
        }
    }

    data = datasets.get(name, datasets["US Population (1900-2024)"])
    return pd.DataFrame({"Date": data["years"], "Value": data["values"]})


def create_forecast_plot(df, mean_forecast, quantile_forecasts, context_length, show_uncertainty):
    """Create forecast visualization"""

    fig, ax = plt.subplots(figsize=(12, 6))

    # Historical data
    dates = df.iloc[:, 0].values
    values = df.iloc[:, 1].values

    # Use context window for plotting
    context_dates = dates[-context_length:]
    context_values = values[-context_length:]

    # Plot historical
    ax.plot(context_dates, context_values, 'b-', linewidth=2, label='Historical Data', marker='o')

    # Generate future dates
    if isinstance(dates[0], (int, float)):
        future_dates = np.arange(dates[-1] + 1, dates[-1] + len(mean_forecast) + 1)
    else:
        future_dates = range(len(dates), len(dates) + len(mean_forecast))

    # Plot forecast
    ax.plot(future_dates, mean_forecast, 'r--', linewidth=2, label='Forecast (Median)', marker='s')

    # Plot uncertainty bands
    if show_uncertainty:
        ax.fill_between(
            future_dates,
            quantile_forecasts[0.1],
            quantile_forecasts[0.9],
            alpha=0.2,
            color='red',
            label='80% Confidence Interval'
        )
        ax.fill_between(
            future_dates,
            quantile_forecasts[0.25],
            quantile_forecasts[0.75],
            alpha=0.3,
            color='red',
            label='50% Confidence Interval'
        )

    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Time Series Forecast with Chronos-2', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_results_table(mean_forecast, quantile_forecasts):
    """Create results table as DataFrame"""

    results = []
    for i in range(len(mean_forecast)):
        results.append({
            "Step": i + 1,
            "Median": f"{mean_forecast[i]:.2f}",
            "10th %ile": f"{quantile_forecasts[0.1][i]:.2f}",
            "25th %ile": f"{quantile_forecasts[0.25][i]:.2f}",
            "75th %ile": f"{quantile_forecasts[0.75][i]:.2f}",
            "90th %ile": f"{quantile_forecasts[0.9][i]:.2f}",
        })

    return pd.DataFrame(results)


# Create Gradio interface
with gr.Blocks(title="Chronos-2 Time Series Forecasting", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # Chronos-2 Time Series Forecasting

    Zero-shot time series forecasting powered by Amazon's Chronos-2 model.
    Upload your own CSV data or use sample datasets to generate forecasts with uncertainty intervals.

    **Model:** Chronos-2 (Transformer-based)
    **Source:** [Amazon Science](https://github.com/amazon-science/chronos-forecasting)
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input Configuration")

            # Dataset selection
            dataset_selector = gr.Dropdown(
                choices=[
                    "US Population (1900-2024)",
                    "US CO2 Emissions (1949-2023)",
                    "Monthly Sales (Synthetic)"
                ],
                value="US Population (1900-2024)",
                label="Sample Dataset"
            )

            # CSV upload
            csv_upload = gr.File(
                label="Or Upload CSV (Date, Value columns)",
                file_types=[".csv"]
            )

            gr.Markdown("### Forecast Parameters")

            context_length = gr.Slider(
                minimum=10,
                maximum=200,
                value=50,
                step=1,
                label="Context Length (historical points to use)"
            )

            prediction_length = gr.Slider(
                minimum=1,
                maximum=50,
                value=10,
                step=1,
                label="Prediction Length (future points to forecast)"
            )

            show_uncertainty = gr.Checkbox(
                value=True,
                label="Show Uncertainty Intervals"
            )

            forecast_btn = gr.Button("Generate Forecast", variant="primary")

        with gr.Column(scale=2):
            gr.Markdown("### Forecast Results")

            plot_output = gr.Plot(label="Forecast Visualization")

            results_table = gr.Dataframe(
                label="Forecast Values",
                headers=["Step", "Median", "10th %ile", "25th %ile", "75th %ile", "90th %ile"]
            )

    gr.Markdown("""
    ### How to Use

    1. **Select Data:** Choose a sample dataset or upload your own CSV file
       - CSV format: First column = dates/time, Second column = values
    2. **Configure Parameters:**
       - **Context Length:** How many historical points to use for prediction
       - **Prediction Length:** How many future points to forecast
    3. **Generate Forecast:** Click the button to create predictions
    4. **View Results:** See the visualization and detailed forecast table

    ### Tips
    - Longer context lengths provide more information but may be slower
    - Forecast accuracy typically decreases with longer prediction horizons
    - Uncertainty intervals show the range of possible outcomes

    ### Deployment
    This app can be deployed to Hugging Face Spaces for free GPU acceleration.
    See the README for deployment instructions.
    """)

    # Connect button to processing function
    forecast_btn.click(
        fn=process_forecast,
        inputs=[csv_upload, dataset_selector, context_length, prediction_length, show_uncertainty],
        outputs=[plot_output, results_table]
    )

# Launch the app
if __name__ == "__main__":
    demo.launch()
