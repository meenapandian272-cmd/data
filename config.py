"""
Configuration file for Time Series Forecasting Project
Modify these parameters to customize the experiment
"""

import torch

# ============================================================================
# DATA GENERATION CONFIG
# ============================================================================
DATA_CONFIG = {
    'n_samples': 10000,          # Total number of time steps
    'n_features': 5,             # Number of variables/features
    'seed': 42,                  # Random seed for reproducibility
}

# ============================================================================
# PREPROCESSING CONFIG
# ============================================================================
PREPROCESS_CONFIG = {
    'seq_length': 48,            # Length of input sequences (hours)
    'forecast_horizon': 1,       # Steps ahead to forecast
    'scaler_type': 'standard',   # 'standard' or 'minmax'
    'train_ratio': 0.70,         # Proportion of data for training
    'val_ratio': 0.15,           # Proportion of data for validation
    'test_ratio': 0.15,          # Proportion of data for testing
    'batch_size': 64,            # Batch size for training
}

# ============================================================================
# MODEL ARCHITECTURES CONFIG
# ============================================================================

# Baseline LSTM Configuration
BASELINE_LSTM_CONFIG = {
    'hidden_size': 128,
    'num_layers': 2,
    'dropout': 0.1,
}

# Attention LSTM Configuration
ATTENTION_LSTM_CONFIG = {
    'hidden_size': 128,
    'num_layers': 2,
    'dropout': 0.2,
}

# Transformer Configuration
TRANSFORMER_CONFIG = {
    'd_model': 128,              # Model dimension
    'n_heads': 4,                # Number of attention heads
    'n_layers': 3,               # Number of encoder layers
    'd_ff': 512,                 # Feed-forward dimension
    'dropout': 0.1,              # Dropout rate
}

# ============================================================================
# TRAINING CONFIG
# ============================================================================
TRAINING_CONFIG = {
    'n_epochs': 100,             # Maximum number of epochs
    'patience': 15,              # Early stopping patience
    'min_delta': 1e-4,           # Minimum improvement for early stopping
    
    # Optimizer settings
    'optimizer': 'adam',         # 'adam', 'adamw', 'sgd'
    'learning_rate_lstm': 0.001,
    'learning_rate_transformer': 0.0005,
    'weight_decay': 1e-5,
    
    # Learning rate scheduler
    'scheduler_type': 'plateau',  # 'plateau', 'step', 'cosine'
    'scheduler_factor': 0.5,      # LR reduction factor
    'scheduler_patience': 5,      # Patience for LR reduction
    
    # Regularization
    'gradient_clip': 1.0,         # Max gradient norm
    'dropout': 0.1,
    
    # Reproducibility
    'seed': 42,
}

# ============================================================================
# EVALUATION CONFIG
# ============================================================================
EVALUATION_CONFIG = {
    'metrics': ['RMSE', 'MAE', 'R2', 'MAPE'],
    'n_samples_plot': 300,        # Number of samples in prediction plots
    'visualize_attention': True,
    'generate_plots': True,
}

# ============================================================================
# PATHS CONFIG
# ============================================================================
PATHS_CONFIG = {
    # Data paths
    'data_dir': 'data/',
    'data_file': 'data/synthetic_timeseries.csv',
    
    # Model save paths
    'models_dir': 'models/',
    'baseline_lstm_path': 'models/baseline_lstm.pt',
    'attention_lstm_path': 'models/attention_lstm.pt',
    'transformer_path': 'models/transformer.pt',
    
    # Results paths
    'results_dir': 'results/',
    'plots_dir': 'results/',
    'logs_dir': 'logs/',
}

# ============================================================================
# DEVICE CONFIG
# ============================================================================
DEVICE_CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,             # DataLoader workers
    'pin_memory': True,           # Pin memory for faster GPU transfer
}

# ============================================================================
# EXPERIMENT TRACKING CONFIG
# ============================================================================
EXPERIMENT_CONFIG = {
    'experiment_name': 'attention_timeseries_v1',
    'track_gradients': False,
    'save_checkpoints': True,
    'checkpoint_frequency': 10,   # Save every N epochs
    'log_frequency': 1,           # Log every N batches
}

# ============================================================================
# ADVANCED FEATURES CONFIG (for future extensions)
# ============================================================================
ADVANCED_CONFIG = {
    # Cross-validation
    'use_cross_validation': False,
    'n_splits': 5,
    
    # Hyperparameter optimization
    'use_hyperopt': False,
    'n_trials': 50,
    
    # Ensemble methods
    'use_ensemble': False,
    'ensemble_models': ['lstm', 'attention_lstm', 'transformer'],
    
    # Multi-step forecasting
    'multi_step_ahead': False,
    'forecast_horizons': [1, 6, 24],
    
    # Probabilistic forecasting
    'probabilistic': False,
    'quantiles': [0.1, 0.5, 0.9],
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_config_summary():
    """Print configuration summary"""
    print("\n" + "="*70)
    print("CONFIGURATION SUMMARY")
    print("="*70)
    
    print(f"\nData Configuration:")
    print(f"  Samples: {DATA_CONFIG['n_samples']}")
    print(f"  Features: {DATA_CONFIG['n_features']}")
    
    print(f"\nPreprocessing:")
    print(f"  Sequence Length: {PREPROCESS_CONFIG['seq_length']}")
    print(f"  Batch Size: {PREPROCESS_CONFIG['batch_size']}")
    print(f"  Train/Val/Test: "
          f"{PREPROCESS_CONFIG['train_ratio']:.0%}/"
          f"{PREPROCESS_CONFIG['val_ratio']:.0%}/"
          f"{PREPROCESS_CONFIG['test_ratio']:.0%}")
    
    print(f"\nTraining:")
    print(f"  Max Epochs: {TRAINING_CONFIG['n_epochs']}")
    print(f"  Patience: {TRAINING_CONFIG['patience']}")
    print(f"  Device: {DEVICE_CONFIG['device']}")
    
    print(f"\nModels:")
    print(f"  Transformer: d_model={TRANSFORMER_CONFIG['d_model']}, "
          f"heads={TRANSFORMER_CONFIG['n_heads']}, "
          f"layers={TRANSFORMER_CONFIG['n_layers']}")
    print(f"  Attention LSTM: hidden={ATTENTION_LSTM_CONFIG['hidden_size']}, "
          f"layers={ATTENTION_LSTM_CONFIG['num_layers']}")
    
    print("="*70 + "\n")

def validate_config():
    """Validate configuration parameters"""
    # Check data config
    assert DATA_CONFIG['n_samples'] > 0, "n_samples must be positive"
    assert DATA_CONFIG['n_features'] > 0, "n_features must be positive"
    
    # Check preprocessing
    assert PREPROCESS_CONFIG['seq_length'] > 0, "seq_length must be positive"
    assert 0 < PREPROCESS_CONFIG['train_ratio'] < 1, "train_ratio must be in (0,1)"
    ratios = (PREPROCESS_CONFIG['train_ratio'] + 
              PREPROCESS_CONFIG['val_ratio'] + 
              PREPROCESS_CONFIG['test_ratio'])
    assert abs(ratios - 1.0) < 1e-6, "Train/Val/Test ratios must sum to 1"
    
    # Check model config
    assert TRANSFORMER_CONFIG['d_model'] % TRANSFORMER_CONFIG['n_heads'] == 0, \
        "d_model must be divisible by n_heads"
    
    # Check training config
    assert TRAINING_CONFIG['n_epochs'] > 0, "n_epochs must be positive"
    assert TRAINING_CONFIG['learning_rate_lstm'] > 0, "learning_rate must be positive"
    
    print("✓ Configuration validated successfully")

# ============================================================================
# USAGE EXAMPLES
# ============================================================================

"""
Example usage in other files:

from config import (
    DATA_CONFIG, 
    PREPROCESS_CONFIG, 
    TRAINING_CONFIG,
    TRANSFORMER_CONFIG,
    get_config_summary
)

# Print configuration
get_config_summary()

# Use in data generation
generator = SyntheticTimeSeriesGenerator(
    n_samples=DATA_CONFIG['n_samples'],
    n_features=DATA_CONFIG['n_features'],
    seed=DATA_CONFIG['seed']
)

# Use in preprocessing
train_loader, val_loader, test_loader, info = load_and_preprocess(
    seq_length=PREPROCESS_CONFIG['seq_length'],
    batch_size=PREPROCESS_CONFIG['batch_size'],
    scaler_type=PREPROCESS_CONFIG['scaler_type']
)

# Use in model creation
model = TimeSeriesTransformer(
    input_size=info['n_features'],
    d_model=TRANSFORMER_CONFIG['d_model'],
    n_heads=TRANSFORMER_CONFIG['n_heads'],
    n_layers=TRANSFORMER_CONFIG['n_layers'],
    d_ff=TRANSFORMER_CONFIG['d_ff'],
    output_size=info['n_features'],
    seq_len=info['seq_length'],
    dropout=TRANSFORMER_CONFIG['dropout']
)
"""

if __name__ == "__main__":
    # Validate and display configuration
    validate_config()
    get_config_summary()