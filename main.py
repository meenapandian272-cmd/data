"""
Advanced Time Series Forecasting with Attention-based Neural Networks
Main execution script
"""

import os
import json
import torch
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_generator import SyntheticTimeSeriesGenerator
from data_preprocessing import load_and_preprocess
from attention_models import TimeSeriesTransformer, AttentionLSTM
from training import TimeSeriesTrainer, train_baseline_models
from evaluation import ModelEvaluator, compare_models

def setup_directories():
    """Create necessary directories"""
    directories = ['data', 'models', 'results', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Directories created successfully")

def generate_synthetic_data():
    """Generate synthetic time series dataset"""
    print("\n" + "="*70)
    print("STEP 1: Generating Synthetic Time Series Dataset")
    print("="*70)
    
    generator = SyntheticTimeSeriesGenerator(
        n_samples=10000,
        n_features=5,
        seed=42
    )
    
    df = generator.save_data('data/synthetic_timeseries.csv')
    print(f"\n✓ Dataset generated with shape: {df.shape}")
    return df

def preprocess_data():
    """Load and preprocess the dataset"""
    print("\n" + "="*70)
    print("STEP 2: Data Preprocessing and Sequence Creation")
    print("="*70)
    
    train_loader, val_loader, test_loader, info = load_and_preprocess(
        data_path='data/synthetic_timeseries.csv',
        seq_length=48,  # Use 48 hours to predict next hour
        forecast_horizon=1,
        batch_size=64,
        scaler_type='standard'
    )
    
    print(f"\n✓ Data preprocessing complete")
    print(f"  - Training batches: {len(train_loader)}")
    print(f"  - Validation batches: {len(val_loader)}")
    print(f"  - Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader, info

def train_attention_lstm(train_loader, val_loader, info):
    """Train LSTM with custom attention mechanism"""
    print("\n" + "="*70)
    print("STEP 3: Training LSTM with Custom Additive Attention")
    print("="*70)
    
    model = AttentionLSTM(
        input_size=info['n_features'],
        hidden_size=128,
        num_layers=2,
        output_size=info['n_features'],
        dropout=0.2
    )
    
    trainer = TimeSeriesTrainer(model)
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=100,
        learning_rate=0.001,
        patience=15,
        save_path='models/attention_lstm.pt'
    )
    
    # Plot training history
    trainer.plot_training_history(history, 'results/attention_lstm_history.png')
    
    print(f"\n✓ Attention LSTM trained successfully")
    print(f"  - Best validation loss: {history['best_val_loss']:.6f}")
    print(f"  - Best epoch: {history['best_epoch']}")
    
    return model, trainer, history

def train_transformer(train_loader, val_loader, info):
    """Train Transformer-based model"""
    print("\n" + "="*70)
    print("STEP 4: Training Transformer Encoder Model")
    print("="*70)
    
    model = TimeSeriesTransformer(
        input_size=info['n_features'],
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        output_size=info['n_features'],
        seq_len=info['seq_length'],
        dropout=0.1
    )
    
    trainer = TimeSeriesTrainer(model)
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=100,
        learning_rate=0.0005,
        patience=15,
        save_path='models/transformer.pt'
    )
    
    # Plot training history
    trainer.plot_training_history(history, 'results/transformer_history.png')
    
    print(f"\n✓ Transformer trained successfully")
    print(f"  - Best validation loss: {history['best_val_loss']:.6f}")
    print(f"  - Best epoch: {history['best_epoch']}")
    
    return model, trainer, history

def evaluate_models(models_dict, test_loader, info):
    """Evaluate all models and generate comparison report"""
    print("\n" + "="*70)
    print("STEP 5: Model Evaluation and Performance Comparison")
    print("="*70)
    
    # Compare all models
    comparison_df = compare_models(
        models_dict=models_dict,
        test_loader=test_loader,
        preprocessor=info['preprocessor']
    )
    
    print("\n" + "="*70)
    print("MODEL COMPARISON SUMMARY")
    print("="*70)
    print(comparison_df[['Model', 'RMSE', 'MAE', 'R2', 'MAPE']].to_string(index=False))
    
    # Detailed evaluation for best model
    best_model_name = comparison_df.iloc[0]['Model']
    print(f"\n{'='*70}")
    print(f"Detailed Analysis: {best_model_name} (Best Model)")
    print(f"{'='*70}")
    
    best_model = models_dict[best_model_name]['model']
    evaluator = ModelEvaluator(best_model)
    metrics, predictions, ground_truth, attentions = evaluator.evaluate(
        test_loader, 
        info['preprocessor']
    )
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Plot predictions for multiple features
    for feature_idx in range(min(3, info['n_features'])):
        evaluator.plot_predictions(
            ground_truth, 
            predictions,
            n_samples=300,
            feature_idx=feature_idx,
            save_path=f'results/predictions_feature_{feature_idx+1}.png'
        )
    
    # Plot error distribution
    evaluator.plot_error_distribution(
        ground_truth, 
        predictions,
        save_path='results/error_distribution.png'
    )
    
    # Visualize attention weights (if available)
    if attentions is not None:
        evaluator.visualize_attention_weights(
            attentions,
            sample_idx=0,
            save_path='results/attention_weights.png'
        )
    
    print(f"\n✓ Evaluation complete. Results saved to 'results/' directory")
    
    return comparison_df, metrics

def save_project_summary(comparison_df, info):
    """Save comprehensive project summary"""
    print("\n" + "="*70)
    print("STEP 6: Generating Project Summary")
    print("="*70)
    
    summary = {
        'project': 'Advanced Time Series Forecasting with Attention-based Neural Networks',
        'dataset': {
            'n_samples': 10000,
            'n_features': info['n_features'],
            'sequence_length': info['seq_length'],
            'train_samples': info['train_size'],
            'val_samples': info['val_size'],
            'test_samples': info['test_size']
        },
        'models_trained': list(comparison_df['Model'].values),
        'best_model': comparison_df.iloc[0]['Model'],
        'best_metrics': {
            'RMSE': float(comparison_df.iloc[0]['RMSE']),
            'MAE': float(comparison_df.iloc[0]['MAE']),
            'R2': float(comparison_df.iloc[0]['R2']),
            'MAPE': float(comparison_df.iloc[0]['MAPE'])
        },
        'model_comparison': comparison_df.to_dict('records')
    }
    
    # Save as JSON
    with open('results/project_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print("\n✓ Project summary saved to 'results/project_summary.json'")
    
    # Print final summary
    print("\n" + "="*70)
    print("PROJECT EXECUTION SUMMARY")
    print("="*70)
    print(f"\n✓ Dataset: {summary['dataset']['n_samples']} samples, "
          f"{summary['dataset']['n_features']} features")
    print(f"✓ Sequence length: {summary['dataset']['sequence_length']} time steps")
    print(f"✓ Models trained: {', '.join(summary['models_trained'])}")
    print(f"✓ Best model: {summary['best_model']}")
    print(f"✓ Best RMSE: {summary['best_metrics']['RMSE']:.4f}")
    print(f"✓ Best MAE: {summary['best_metrics']['MAE']:.4f}")
    print(f"✓ Best R²: {summary['best_metrics']['R2']:.4f}")
    print(f"\n{'='*70}")
    print("All models, results, and visualizations saved successfully!")
    print(f"{'='*70}\n")

def main():
    """Main execution pipeline"""
    print("\n" + "="*70)
    print(" ADVANCED TIME SERIES FORECASTING WITH ATTENTION MECHANISMS")
    print("="*70)
    print("\nProject: Attention-based Neural Networks for Time Series")
    print("Author: AI-Powered Implementation")
    print("Description: Production-ready deep learning solution for")
    print("             multivariate time series forecasting")
    print("="*70)
    
    # Setup
    setup_directories()
    
    # Step 1: Generate data
    df = generate_synthetic_data()
    
    # Step 2: Preprocess data
    train_loader, val_loader, test_loader, info = preprocess_data()
    
    # Step 3: Train baseline LSTM
    baselines = train_baseline_models(train_loader, val_loader, info)
    
    # Step 4: Train Attention LSTM
    attn_lstm, attn_lstm_trainer, attn_lstm_history = train_attention_lstm(
        train_loader, val_loader, info
    )
    
    # Step 5: Train Transformer
    transformer, transformer_trainer, transformer_history = train_transformer(
        train_loader, val_loader, info
    )
    
    # Combine all models for comparison
    all_models = {
        'Baseline LSTM': baselines['LSTM'],
        'Attention LSTM': {
            'model': attn_lstm,
            'trainer': attn_lstm_trainer,
            'history': attn_lstm_history
        },
        'Transformer': {
            'model': transformer,
            'trainer': transformer_trainer,
            'history': transformer_history
        }
    }
    
    # Step 6: Evaluate and compare
    comparison_df, best_metrics = evaluate_models(all_models, test_loader, info)
    
    # Step 7: Save summary
    save_project_summary(comparison_df, info)
    
    print("\n✓✓✓ PROJECT COMPLETED SUCCESSFULLY ✓✓✓\n")

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    main()