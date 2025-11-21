import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import os

class ModelEvaluator:
    """
    Comprehensive evaluation suite for time series forecasting models.
    Computes various metrics and generates visualizations.
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        
    def compute_metrics(self, y_true, y_pred):
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: ground truth values (n_samples, n_features)
            y_pred: predicted values (n_samples, n_features)
            
        Returns:
            dictionary of metrics
        """
        # Reshape if needed
        if len(y_true.shape) == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        
        metrics = {}
        
        # Overall metrics
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        metrics['R2'] = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        metrics['MAPE'] = mape
        
        # Per-feature metrics
        n_features = y_true.shape[1]
        for i in range(n_features):
            metrics[f'RMSE_feature_{i+1}'] = np.sqrt(
                mean_squared_error(y_true[:, i], y_pred[:, i])
            )
            metrics[f'MAE_feature_{i+1}'] = mean_absolute_error(
                y_true[:, i], y_pred[:, i]
            )
        
        return metrics
    
    def predict(self, data_loader):
        """
        Generate predictions on a dataset.
        
        Args:
            data_loader: DataLoader for the dataset
            
        Returns:
            predictions, ground_truth, attention_weights (if available)
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        all_attentions = []
        
        with torch.no_grad():
            for sequences, targets in data_loader:
                sequences = sequences.to(self.device)
                outputs = self.model(sequences)
                
                # Handle models that return attention weights
                if isinstance(outputs, tuple):
                    preds, attention = outputs
                    all_attentions.append(attention)
                else:
                    preds = outputs
                
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.numpy())
        
        predictions = np.vstack(all_preds)
        ground_truth = np.vstack(all_targets)
        
        if all_attentions:
            return predictions, ground_truth, all_attentions
        return predictions, ground_truth, None
    
    def evaluate(self, test_loader, preprocessor=None):
        """
        Evaluate model on test set.
        
        Args:
            test_loader: DataLoader for test data
            preprocessor: preprocessor object for inverse transform
            
        Returns:
            metrics dictionary
        """
        predictions, ground_truth, attentions = self.predict(test_loader)
        
        # Inverse transform if preprocessor provided
        if preprocessor is not None:
            predictions = preprocessor.inverse_transform(predictions)
            ground_truth = preprocessor.inverse_transform(ground_truth)
        
        # Compute metrics
        metrics = self.compute_metrics(ground_truth, predictions)
        
        return metrics, predictions, ground_truth, attentions
    
    def plot_predictions(self, ground_truth, predictions, n_samples=200, 
                        feature_idx=0, save_path='results/predictions.png'):
        """
        Plot actual vs predicted values for visualization.
        
        Args:
            ground_truth: actual values
            predictions: predicted values
            n_samples: number of samples to plot
            feature_idx: which feature to plot
            save_path: path to save the plot
        """
        plt.figure(figsize=(15, 6))
        
        # Limit samples for clarity
        plot_samples = min(n_samples, len(ground_truth))
        indices = np.arange(plot_samples)
        
        plt.plot(indices, ground_truth[:plot_samples, feature_idx], 
                label='Actual', linewidth=2, alpha=0.8)
        plt.plot(indices, predictions[:plot_samples, feature_idx], 
                label='Predicted', linewidth=2, alpha=0.8)
        
        plt.xlabel('Time Step', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.title(f'Actual vs Predicted Values (Feature {feature_idx+1})', 
                 fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions plot saved to {save_path}")
        plt.close()
    
    def plot_error_distribution(self, ground_truth, predictions, 
                               save_path='results/error_distribution.png'):
        """Plot the distribution of prediction errors"""
        errors = ground_truth - predictions
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Error distribution
        axes[0].hist(errors.flatten(), bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Prediction Error', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Error Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Scatter plot
        axes[1].scatter(ground_truth.flatten(), predictions.flatten(), 
                       alpha=0.3, s=10)
        min_val = min(ground_truth.min(), predictions.min())
        max_val = max(ground_truth.max(), predictions.max())
        axes[1].plot([min_val, max_val], [min_val, max_val], 
                    'r--', linewidth=2, label='Perfect Prediction')
        axes[1].set_xlabel('Actual Values', fontsize=12)
        axes[1].set_ylabel('Predicted Values', fontsize=12)
        axes[1].set_title('Actual vs Predicted Scatter', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error distribution plot saved to {save_path}")
        plt.close()
    
    def visualize_attention_weights(self, attention_weights, sample_idx=0, 
                                   save_path='results/attention_weights.png'):
        """
        Visualize attention weights to interpret model behavior.
        
        Args:
            attention_weights: attention weights from model
            sample_idx: which sample to visualize
            save_path: path to save the plot
        """
        if attention_weights is None:
            print("No attention weights available for visualization")
            return
        
        # Handle different attention formats
        if isinstance(attention_weights, list):
            if len(attention_weights) > 0:
                attn = attention_weights[sample_idx]
                if isinstance(attn, torch.Tensor):
                    attn = attn.cpu().numpy()
                
                # For multi-head attention
                if len(attn.shape) == 3:
                    # Average across heads
                    attn = attn.mean(axis=0)
                
                plt.figure(figsize=(12, 8))
                sns.heatmap(attn, cmap='viridis', cbar=True, 
                           xticklabels=5, yticklabels=5)
                plt.xlabel('Key Position', fontsize=12)
                plt.ylabel('Query Position', fontsize=12)
                plt.title('Attention Weights Heatmap', fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Attention weights plot saved to {save_path}")
                plt.close()


def compare_models(models_dict, test_loader, preprocessor=None):
    """
    Compare multiple models and generate comparison report.
    
    Args:
        models_dict: dictionary of {model_name: model}
        test_loader: test data loader
        preprocessor: preprocessor for inverse transform
        
    Returns:
        comparison DataFrame
    """
    results = []
    
    for model_name, model_info in models_dict.items():
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print(f"{'='*50}")
        
        evaluator = ModelEvaluator(model_info['model'])
        metrics, preds, truth, attns = evaluator.evaluate(test_loader, preprocessor)
        
        # Store results
        result = {'Model': model_name}
        result.update(metrics)
        results.append(result)
        
        # Print metrics
        print(f"\nMetrics for {model_name}:")
        print(f"  RMSE: {metrics['RMSE']:.4f}")
        print(f"  MAE:  {metrics['MAE']:.4f}")
        print(f"  R2:   {metrics['R2']:.4f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('RMSE')
    
    # Save to CSV
    os.makedirs('results', exist_ok=True)
    comparison_df.to_csv('results/model_comparison.csv', index=False)
    print(f"\nComparison results saved to results/model_comparison.csv")
    
    return comparison_df