# Setup and Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster training
- (Optional) Git for version control

## Step-by-Step Installation

### 1. Create Project Directory

```bash
# Create project directory
mkdir time-series-forecasting
cd time-series-forecasting
```

### 2. Set Up Virtual Environment

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Project Structure Setup

Create the following directory structure:

```bash
time-series-forecasting/
├── data/                    # Will be auto-created
├── models/                  # Will be auto-created
├── results/                 # Will be auto-created
├── logs/                    # Will be auto-created
├── data_generator.py
├── data_preprocessing.py
├── attention_models.py
├── training.py
├── evaluation.py
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── SETUP_GUIDE.md
```

## Running the Project

### Quick Start

```bash
# Run the complete pipeline
python main.py
```

This will:
1. Generate synthetic data
2. Preprocess the dataset
3. Train all models
4. Evaluate and compare
5. Generate visualizations
6. Save results

Expected runtime: ~30-45 minutes on CPU, ~10-15 minutes on GPU

### Step-by-Step Execution

If you prefer to run components separately:

```python
# 1. Generate data
from data_generator import SyntheticTimeSeriesGenerator
generator = SyntheticTimeSeriesGenerator(n_samples=10000, n_features=5)
df = generator.save_data('data/synthetic_timeseries.csv')

# 2. Preprocess
from data_preprocessing import load_and_preprocess
train_loader, val_loader, test_loader, info = load_and_preprocess(
    data_path='data/synthetic_timeseries.csv',
    seq_length=48,
    batch_size=64
)

# 3. Train a model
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
history = trainer.train(
    train_loader, val_loader,
    n_epochs=50,
    save_path='models/my_transformer.pt'
)

# 4. Evaluate
from evaluation import ModelEvaluator
evaluator = ModelEvaluator(model)
metrics, preds, truth, attn = evaluator.evaluate(test_loader, info['preprocessor'])
print(f"Test RMSE: {metrics['RMSE']:.4f}")
```

## Configuration Options

### Hyperparameters

Edit in `main.py` or create a `config.py`:

```python
CONFIG = {
    # Data
    'n_samples': 10000,
    'n_features': 5,
    'seq_length': 48,
    'forecast_horizon': 1,
    'batch_size': 64,
    
    # Model
    'd_model': 128,
    'n_heads': 4,
    'n_layers': 3,
    'd_ff': 512,
    'dropout': 0.1,
    
    # Training
    'n_epochs': 100,
    'learning_rate': 0.001,
    'patience': 15,
    
    # Paths
    'data_path': 'data/synthetic_timeseries.csv',
    'model_save_path': 'models/best_model.pt',
    'results_dir': 'results/'
}
```

### GPU Configuration

```python
# Force CPU
device = 'cpu'

# Use GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Specific GPU
device = 'cuda:0'  # First GPU
```

## Troubleshooting

### Issue: Out of Memory

**Solution:**
```python
# Reduce batch size
batch_size = 32  # or 16

# Reduce model size
d_model = 64
n_layers = 2

# Use gradient accumulation
accumulation_steps = 4
```

### Issue: Slow Training

**Solution:**
```bash
# Check GPU usage
nvidia-smi  # Should show Python process

# Reduce sequence length
seq_length = 24

# Use mixed precision training
from torch.cuda.amp import autocast, GradScaler
```

### Issue: Poor Performance

**Solution:**
```python
# Increase sequence length for more context
seq_length = 96

# More training epochs
n_epochs = 200

# Adjust learning rate
learning_rate = 0.0005  # Lower for stability
```

### Issue: Import Errors

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Reinstall packages
pip install -r requirements.txt --force-reinstall
```

## Testing the Installation

Run these commands to verify everything works:

```bash
# Test data generation
python -c "from data_generator import SyntheticTimeSeriesGenerator; g = SyntheticTimeSeriesGenerator(100, 3); df = g.generate(); print('✓ Data generation works')"

# Test model import
python -c "from attention_models import TimeSeriesTransformer; print('✓ Models import successfully')"

# Test training
python -c "from training import TimeSeriesTrainer; print('✓ Training module works')"

# Test evaluation
python -c "from evaluation import ModelEvaluator; print('✓ Evaluation module works')"
```

## Performance Optimization

### For CPU Training

```python
# Use all available cores
torch.set_num_threads(torch.get_num_threads())

# Enable CPU optimizations
import torch.backends.mkl as mkl
mkl.set_num_threads(4)
```

### For GPU Training

```python
# Enable cuDNN benchmark mode
torch.backends.cudnn.benchmark = True

# Use mixed precision
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## Development Setup

For contributing or extending the project:

```bash
# Install development dependencies
pip install pytest black flake8 mypy

# Format code
black *.py

# Run linter
flake8 *.py

# Type checking
mypy *.py
```

## VS Code Setup

Recommended `settings.json`:

```json
{
    "python.defaultInterpreterPath": "./venv/bin/python",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "editor.formatOnSave": true,
    "files.autoSave": "onFocusChange"
}
```

Recommended extensions:
- Python (Microsoft)
- PyLance
- Python Docstring Generator
- GitLens

## Jupyter Notebook Setup (Optional)

```bash
# Install Jupyter
pip install jupyter notebook ipykernel

# Create kernel
python -m ipykernel install --user --name=timeseries-env

# Start notebook
jupyter notebook
```

## Docker Setup (Optional)

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
```

Build and run:

```bash
docker build -t timeseries-forecasting .
docker run -v $(pwd)/results:/app/results timeseries-forecasting
```

## Next Steps

After successful installation:

1. **Read the README**: Understand project structure
2. **Review PROJECT_REPORT**: Deep dive into architecture
3. **Run main.py**: Generate baseline results
4. **Experiment**: Modify hyperparameters
5. **Extend**: Add your own models or datasets

## Support

If you encounter issues:

1. Check this guide's troubleshooting section
2. Review error messages carefully
3. Ensure all dependencies are correctly installed
4. Verify Python version compatibility
5. Check GPU drivers if using CUDA

## System Requirements

**Minimum:**
- CPU: 2 cores
- RAM: 8 GB
- Storage: 2 GB
- OS: Windows 10, macOS 10.14+, Ubuntu 18.04+

**Recommended:**
- CPU: 4+ cores
- RAM: 16 GB
- GPU: NVIDIA GPU with 6GB+ VRAM
- Storage: 5 GB SSD
- OS: Latest version

---

**Installation complete!** You're ready to run advanced time series forecasting experiments.