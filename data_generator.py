import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

class SyntheticTimeSeriesGenerator:
    """
    Generates synthetic multivariate time series data with:
    - Multiple correlated series
    - Clear trends
    - Seasonality patterns (daily/weekly)
    - Regime shifts
    - Noise spikes
    """

    def __init__(self, n_samples=10000, n_features=5, seed=42):
        self.n_samples = n_samples
        self.n_features = n_features
        np.random.seed(seed)

    def generate(self):
        """Generate synthetic multivariate time series dataset"""

        print(">> Generating synthetic dataset...", flush=True)

        # Generate time index
        start_date = datetime(2020, 1, 1)
        dates = [start_date + timedelta(hours=i) for i in range(self.n_samples)]

        # Initialize data array
        data = np.zeros((self.n_samples, self.n_features))

        # Generate base trends + seasonality
        for i in range(self.n_features):
            trend = np.linspace(0, 10 + i*2, self.n_samples)

            daily_season = 5 * np.sin(2 * np.pi * np.arange(self.n_samples) / 24)
            weekly_season = 3 * np.sin(2 * np.pi * np.arange(self.n_samples) / 168)

            data[:, i] = trend + daily_season + weekly_season

        # Ensuring valid correlation matrix (positive semi-definite)
        random_matrix = np.random.rand(self.n_features, self.n_features)
        correlation_matrix = np.dot(random_matrix, random_matrix.T)
        np.fill_diagonal(correlation_matrix, correlation_matrix.diagonal() + 1)

        noise = np.random.multivariate_normal(
            mean=np.zeros(self.n_features),
            cov=correlation_matrix,
            size=self.n_samples
        )
        data += noise * 2

        # Regime shifts
        regime_points = [2000, 5000, 7500]
        for point in regime_points:
            shift = np.random.randn(self.n_features) * 5
            data[point:] += shift

        # Noise spikes
        n_spikes = 50
        spike_indices = np.random.choice(self.n_samples, n_spikes, replace=False)
        for idx in spike_indices:
            data[idx] += np.random.randn(self.n_features) * 10

        # Convert to DataFrame
        columns = [f'feature_{i+1}' for i in range(self.n_features)]
        df = pd.DataFrame(data, columns=columns, index=dates)
        df.index.name = 'timestamp'

        print(">> Dataset generation completed.", flush=True)
        return df

    def save_data(self, filename='data/synthetic_timeseries.csv'):
        """Generate and save the dataset"""

        print(">> Saving dataset...", flush=True)

        # Ensure folder exists
        folder = os.path.dirname(filename)
        if folder and not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
            print(f">> Created folder: {folder}", flush=True)

        df = self.generate()

        try:
            df.to_csv(filename)
            print(f"\n>> Dataset successfully saved to: {filename}", flush=True)
        except Exception as e:
            print(f">> ERROR saving file: {e}", flush=True)

        print("\n>> Dataset Shape:", df.shape, flush=True)
        print("\n>> First 5 Rows:\n", df.head(), flush=True)
        print("\n>> Basic Statistics:\n", df.describe(), flush=True)

        return df


if __name__ == "__main__":
    print(">>> Running SyntheticTimeSeriesGenerator Script <<<", flush=True)
    generator = SyntheticTimeSeriesGenerator(n_samples=10000, n_features=5)
    df = generator.save_data('data/synthetic_timeseries.csv')
    print("\n>>> Script Completed <<<", flush=True)
