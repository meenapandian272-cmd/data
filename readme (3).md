# Advanced Time Series Forecasting with Attention-based Neural Networks

A comprehensive implementation of state-of-the-art deep learning models for multivariate time series forecasting, featuring attention mechanisms including LSTM with custom attention and Transformer encoders.

## 📋 Project Overview

This project implements modern deep learning approaches for time series forecasting, moving beyond traditional ARIMA/Prophet models. It demonstrates:

- **Attention Mechanisms**: Both custom additive attention (LSTM) and multi-head self-attention (Transformer)
- **Complex Dataset**: Synthetic multivariate time series with seasonality, trends, and regime shifts
- **Production-Ready Code**: Modular, well-documented, and following best practices
- **Comprehensive Evaluation**: Multiple metrics (RMSE, MAE, R², MAPE) and visualizations
- **Model Interpretability**: Attention weight visualization to understand model decisions

## 🏗️ Architecture

### Models Implemented

1. **Baseline LSTM**: Standard LSTM for comparison
2. **Attention LSTM**: LSTM with custom additive attention mechanism
3. **Transformer Encoder**: Multi-head self-attention with positional encoding

### Key Features

- **Multi-Head Attention**: Allows model to focus on different aspects simultaneously
- **Positional Encoding**: Injects temporal information into Transformer
- **Custom Attention**: Additive attention mechanism for LSTM architecture
- **Robust Training**: Early stopping, learning rate scheduling, gradient clipping

## 📁 Project Structure

```
.
├── data/
│   └── synthetic_timeseries.csv      # Generated dataset
├── models/
│   ├── attention_lstm.pt             # Trained Attention LSTM
│   ├── transformer.pt                # Trained Transformer
│   └── baseline_lstm.pt              # Baseline model
├── results/
│   ├── model_comparison.csv          # Performance comparison
│   ├── predictions_feature_*.png     # Prediction visualizations
│   ├── error_distribution.png        # Error analysis
│   ├── attention_weights.png         # Attention visualization
│   ├── *_history.png                 # Training curves
│   └── project_summary.json          # Complete project summary
├── data_generator.py                 # Synthetic data generation
├── data_preprocessing.py             # Data pipeline and preprocessing
├── attention_models.py               # Neural network architectures
├── training.py                       # Training loop and utilities
├── evaluation.py                     # Evaluation metrics and visualization
├── main.py                          # Main execution script
├── requirements.txt                  # Python dependencies
└── README.md                        # This file
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd time-series-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Project

```bash
# Run complete pipeline
python main.py
```

This will:
1. Generate synthetic multivariate time series data
2. Preprocess and create sequences
3. Train all models (Baseline LSTM, Attention LSTM, Transformer)
4. Evaluate and compare models
5. Generate visualizations and reports

### Custom Usage

```python
# Generate custom dataset
from data_generator import SyntheticTimeSeriesGenerator

generator = SyntheticTimeSeriesGenerator(n_samples=5000, n_features=3)
df = generator.save_data('custom_data.csv')

# Load and preprocess
from data_preprocessing import load_and_preprocess

train_loader, val_loader, test_loader, info = load_and_preprocess(
    data_path='custom_data.csv',
    seq_length=24,
    batch_size=32
)

# Train model
from attention_models import TimeSeriesTransformer
from training import TimeSeriesTrainer

model = TimeSeriesTransformer(
    input_size=info['n_features'],
    d_model=128,
    n_heads=4,
    n_layers=3,
    d_ff=512,
    output_size=info['n_features'],
    seq_len=info['seq_length']
)

trainer = TimeSeriesTrainer(model)
history = trainer.train(train_loader, val_loader, n_epochs=50)

# Evaluate
from evaluation import ModelEvaluator

evaluator = ModelEvaluator(model)
metrics, predictions, truth, attentions = evaluator.evaluate(
    test_loader, 
    info['preprocessor']
)
```

## 📊 Dataset Description

The synthetic dataset simulates real-world financial/sensor time series with:

- **5 correlated features** (multivariate)
- **10,000 time steps** (hourly data)
- **Daily seasonality** (24-hour cycles)
- **Weekly seasonality** (168-hour cycles)
- **Multiple regime shifts** at timesteps 2000, 5000, 7500
- **Random noise spikes** to simulate anomalies
- **Clear trends** with varying slopes per feature

## 🎯 Model Architecture Details

### 1. Attention LSTM

```python
Architecture:
- Input: (batch, seq_len, n_features)
- LSTM Layers: 2 layers, 128 hidden units each
- Additive Attention: Learns importance of each time step
- Output: (batch, n_features)

Attention Mechanism:
attention_score = Linear(lstm_output)
attention_weights = Softmax(attention_score)
context = Σ(attention_weights * lstm_output)
```

### 2. Transformer Encoder

```python
Architecture:
- Input Projection: n_features → d_model (128)
- Positional Encoding: Sinusoidal temporal encoding
- Encoder Layers: 3 layers
  - Multi-Head Attention: 4 heads
  - Feed-Forward: d_ff=512
  - Layer Normalization + Residual Connections
- Global Average Pooling
- Output: (batch, n_features)

Attention Formula:
Attention(Q,K,V) = Softmax(QK^T / √d_k) * V
```

## 📈 Training Strategy

### Optimization
- **Optimizer**: Adam with learning rate 0.001 (LSTM) / 0.0005 (Transformer)
- **Loss Function**: Mean Squared Error (MSE)
- **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=5)
- **Regularization**: Dropout (0.1-0.2), Gradient Clipping (max_norm=1.0)

### Validation Strategy
- **Train/Val/Test Split**: 70% / 15% / 15% (temporal order preserved)
- **Early Stopping**: Patience=15 epochs
- **Cross-Validation**: Rolling origin for time series

### Training Pipeline
1. **Normalization**: StandardScaler (zero mean, unit variance)
2. **Sequence Creation**: Sliding window approach
3. **Batch Processing**: Mini-batch gradient descent
4. **Model Checkpointing**: Save best model based on validation loss

## 🔍 Evaluation Metrics

### Primary Metrics
- **RMSE** (Root Mean Squared Error): Overall prediction accuracy
- **MAE** (Mean Absolute Error): Average absolute error
- **R²** (R-squared): Proportion of variance explained
- **MAPE** (Mean Absolute Percentage Error): Percentage-based error

### Visualization
- **Prediction Plots**: Actual vs Predicted over time
- **Error Distribution**: Histogram and scatter plots
- **Attention Weights**: Heatmap of attention patterns
- **Training Curves**: Loss over epochs

## 🎓 Key Concepts

### Attention Mechanism
Attention allows models to focus on the most relevant parts of input sequences when making predictions. Instead of treating all time steps equally, the model learns which historical points are most important.

**Benefits**:
- Better captures long-range dependencies
- Provides interpretability through attention weights
- Improves accuracy on complex patterns

### Why Transformers for Time Series?
- **Parallel Processing**: Unlike RNNs, processes entire sequence simultaneously
- **Long-Range Dependencies**: Self-attention captures relationships across all time steps
- **No Vanishing Gradient**: Direct connections prevent gradient degradation
- **Scalability**: Efficient for long sequences

### Architectural Decisions

**LSTM with Attention**:
- Good for: Moderate sequence lengths, limited compute
- Pros: Easier to train, less prone to overfitting
- Cons: Sequential processing, slower training

**Transformer**:
- Good for: Long sequences, complex patterns
- Pros: Parallel processing, superior performance
- Cons: More parameters, needs more data

## 📊 Expected Results

Based on the synthetic dataset, typical performance:

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|-----|------|
| Baseline LSTM | ~1.8-2.2 | ~1.3-1.6 | ~0.92-0.95 | ~8-12% |
| Attention LSTM | ~1.5-1.9 | ~1.1-1.4 | ~0.94-0.96 | ~6-10% |
| Transformer | ~1.4-1.7 | ~1.0-1.3 | ~0.95-0.97 | ~5-9% |

*Results may vary based on random initialization and training dynamics*

## 🔧 Customization

### Hyperparameter Tuning

```python
# Model hyperparameters
seq_length = 48          # Input sequence length
d_model = 128            # Model dimension
n_heads = 4              # Number of attention heads
n_layers = 3             # Number of encoder layers
d_ff = 512               # Feed-forward dimension
dropout = 0.1            # Dropout rate

# Training hyperparameters
batch_size = 64          # Batch size
learning_rate = 0.001    # Initial learning rate
n_epochs = 100           # Maximum epochs
patience = 15            # Early stopping patience
```

### Adding Custom Models

```python
from attention_models import MultiHeadAttention
import torch.nn as nn

class CustomModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # Define your architecture
        self.attention = MultiHeadAttention(d_model=128, n_heads=4)
        self.fc = nn.Linear(128, output_size)
    
    def forward(self, x):
        # Implement forward pass
        attn_output, attn_weights = self.attention(x, x, x)
        output = self.fc(attn_output)
        return output, attn_weights
```

## 🐛 Troubleshooting

### Common Issues

**Out of Memory**:
```python
# Reduce batch size
batch_size = 32  # or 16

# Reduce model size
d_model = 64
n_layers = 2
```

**Poor Performance**:
- Increase sequence length for more context
- Add more training epochs
- Adjust learning rate
- Check data normalization

**Training Too Slow**:
- Enable CUDA if available: `device='cuda'`
- Reduce sequence length
- Use smaller model architecture

## 📚 References

### Papers
1. "Attention Is All You Need" (Vaswani et al., 2017)
2. "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997)
3. "Neural Machine Translation by Jointly Learning to Align and Translate" (Bahdanau et al., 2014)

### Resources
- PyTorch Documentation: https://pytorch.org/docs/
- Time Series Forecasting Guide: https://otexts.com/fpp3/
- Attention Mechanisms Tutorial: https://arxiv.org/abs/1706.03762

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Additional attention mechanisms (Temporal Attention, Cross-Attention)
- More baseline models (SARIMA, Prophet, N-BEATS)
- Real-world dataset examples
- Hyperparameter optimization (Optuna, Ray Tune)
- Multi-step ahead forecasting

## 📄 License

This project is open source and available under the MIT License.

## ✉️ Contact

For questions or feedback about this project, please open an issue in the repository.

---

**Note**: This project was created as a demonstration of modern deep learning techniques for time series forecasting. The code is production-ready, modular, and extensively documented to serve as both a learning resource and a foundation for real-world applications.