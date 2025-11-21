import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series forecasting"""
    
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class TimeSeriesPreprocessor:
    """
    Comprehensive preprocessing pipeline for time series data.
    Handles normalization, sequence creation, and train/val/test splitting.
    """
    
    def __init__(self, seq_length=24, forecast_horizon=1, scaler_type='standard'):
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        self.scaler_type = scaler_type
        self.scaler = None
        
    def create_sequences(self, data):
        """
        Create sequences for time series forecasting.
        
        Args:
            data: numpy array of shape (n_samples, n_features)
            
        Returns:
            sequences: (n_sequences, seq_length, n_features)
            targets: (n_sequences, n_features)
        """
        sequences = []
        targets = []
        
        for i in range(len(data) - self.seq_length - self.forecast_horizon + 1):
            seq = data[i:i + self.seq_length]
            target = data[i + self.seq_length + self.forecast_horizon - 1]
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def normalize(self, data, fit=True):
        """
        Normalize the data using specified scaler.
        
        Args:
            data: numpy array or pandas DataFrame
            fit: whether to fit the scaler (True for training data)
            
        Returns:
            normalized data
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        if fit:
            if self.scaler_type == 'standard':
                self.scaler = StandardScaler()
            elif self.scaler_type == 'minmax':
                self.scaler = MinMaxScaler()
            else:
                raise ValueError("scaler_type must be 'standard' or 'minmax'")
            
            normalized = self.scaler.fit_transform(data)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call normalize with fit=True first.")
            normalized = self.scaler.transform(data)
        
        return normalized
    
    def inverse_transform(self, data):
        """Inverse transform the normalized data"""
        if self.scaler is None:
            raise ValueError("Scaler not fitted.")
        return self.scaler.inverse_transform(data)
    
    def prepare_data(self, df, train_ratio=0.7, val_ratio=0.15, batch_size=32):
        """
        Complete preprocessing pipeline.
        
        Args:
            df: pandas DataFrame with time series data
            train_ratio: proportion of data for training
            val_ratio: proportion of data for validation
            batch_size: batch size for DataLoader
            
        Returns:
            train_loader, val_loader, test_loader, preprocessor info
        """
        # Normalize data
        normalized_data = self.normalize(df, fit=True)
        
        # Create sequences
        sequences, targets = self.create_sequences(normalized_data)
        
        # Calculate split indices
        n_samples = len(sequences)
        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)
        
        # Split data (time series order preserved)
        train_seq = sequences[:train_size]
        train_tgt = targets[:train_size]
        
        val_seq = sequences[train_size:train_size + val_size]
        val_tgt = targets[train_size:train_size + val_size]
        
        test_seq = sequences[train_size + val_size:]
        test_tgt = targets[train_size + val_size:]
        
        # Create datasets
        train_dataset = TimeSeriesDataset(train_seq, train_tgt)
        val_dataset = TimeSeriesDataset(val_seq, val_tgt)
        test_dataset = TimeSeriesDataset(test_seq, test_tgt)
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        info = {
            'n_features': df.shape[1],
            'seq_length': self.seq_length,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset),
            'scaler': self.scaler
        }
        
        return train_loader, val_loader, test_loader, info


class RollingOriginValidator:
    """
    Implements rolling origin cross-validation for time series.
    Appropriate for evaluating model performance with temporal dependencies.
    """
    
    def __init__(self, n_splits=5, test_size=100):
        self.n_splits = n_splits
        self.test_size = test_size
        
    def split(self, sequences, targets):
        """
        Generate train/test indices for rolling origin validation.
        
        Yields:
            train_indices, test_indices for each split
        """
        n_samples = len(sequences)
        
        # Calculate initial training size
        init_train_size = n_samples - (self.n_splits * self.test_size)
        
        for i in range(self.n_splits):
            train_end = init_train_size + (i * self.test_size)
            test_start = train_end
            test_end = test_start + self.test_size
            
            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)
            
            yield train_indices, test_indices


def load_and_preprocess(data_path, seq_length=24, forecast_horizon=1, 
                        batch_size=32, scaler_type='standard'):
    """
    Convenience function to load and preprocess data in one call.
    
    Args:
        data_path: path to CSV file
        seq_length: length of input sequences
        forecast_horizon: steps ahead to forecast
        batch_size: batch size for DataLoader
        scaler_type: 'standard' or 'minmax'
        
    Returns:
        train_loader, val_loader, test_loader, info dictionary
    """
    # Load data
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    
    # Initialize preprocessor
    preprocessor = TimeSeriesPreprocessor(
        seq_length=seq_length,
        forecast_horizon=forecast_horizon,
        scaler_type=scaler_type
    )
    
    # Prepare data
    train_loader, val_loader, test_loader, info = preprocessor.prepare_data(
        df, batch_size=batch_size
    )
    
    # Add preprocessor to info
    info['preprocessor'] = preprocessor
    
    print(f"Data loaded successfully:")
    print(f"  Features: {info['n_features']}")
    print(f"  Sequence length: {info['seq_length']}")
    print(f"  Train samples: {info['train_size']}")
    print(f"  Validation samples: {info['val_size']}")
    print(f"  Test samples: {info['test_size']}")
    
    return train_loader, val_loader, test_loader, info