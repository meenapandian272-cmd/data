import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import os

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=1e-4, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class TimeSeriesTrainer:
    """
    Trainer class for time series forecasting models.
    Handles training loop, validation, and model checkpointing.
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, train_loader, optimizer, criterion):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for sequences, targets in train_loader:
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(sequences)
            
            # Handle models that return attention weights
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader, criterion):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(sequences)
                
                # Handle models that return attention weights
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                loss = criterion(outputs, targets)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self, train_loader, val_loader, n_epochs, learning_rate=0.001,
              patience=15, save_path='models/best_model.pt'):
        """
        Complete training loop with validation and early stopping.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            n_epochs: maximum number of epochs
            learning_rate: learning rate for optimizer
            patience: patience for early stopping
            save_path: path to save best model
            
        Returns:
            training history dictionary
        """
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        early_stopping = EarlyStopping(patience=patience)
        
        best_val_loss = float('inf')
        
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(n_epochs):
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate(val_loader, criterion)
            self.val_losses.append(val_loss)
            
            # Update learning rate
            scheduler.step(val_loss)
            
            # Print progress
            print(f"Epoch {epoch+1}/{n_epochs} - "
                  f"Train Loss: {train_loss:.6f} - "
                  f"Val Loss: {val_loss:.6f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, save_path)
                print(f"Model saved to {save_path}")
            
            # Early stopping
            early_stopping(val_loss)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        checkpoint = torch.load(save_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_epoch': checkpoint['epoch'],
            'best_val_loss': checkpoint['val_loss']
        }
        
        return history
    
    def plot_training_history(self, history, save_path='results/training_history.png'):
        """Plot training and validation losses"""
        plt.figure(figsize=(10, 6))
        plt.plot(history['train_losses'], label='Training Loss', linewidth=2)
        plt.plot(history['val_losses'], label='Validation Loss', linewidth=2)
        plt.axvline(history['best_epoch'], color='r', linestyle='--', 
                   label=f"Best Epoch ({history['best_epoch']})")
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss (MSE)', fontsize=12)
        plt.title('Training History', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        plt.close()


def train_baseline_models(train_loader, val_loader, info):
    """
    Train baseline models (SARIMA, RNN/LSTM) for comparison.
    
    Args:
        train_loader: training data loader
        val_loader: validation data loader
        info: dataset information dictionary
        
    Returns:
        dictionary of trained baseline models and their performance
    """
    from attention_models import AttentionLSTM
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    baselines = {}
    
    # Standard LSTM (without attention)
    print("\n=== Training Standard LSTM ===")
    lstm_model = nn.LSTM(
        input_size=info['n_features'],
        hidden_size=128,
        num_layers=2,
        batch_first=True,
        dropout=0.1
    )
    
    # Wrapper for LSTM
    class LSTMWrapper(nn.Module):
        def __init__(self, lstm, output_size):
            super().__init__()
            self.lstm = lstm
            self.fc = nn.Linear(128, output_size)
            
        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out
    
    lstm_wrapped = LSTMWrapper(lstm_model, info['n_features'])
    lstm_trainer = TimeSeriesTrainer(lstm_wrapped, device)
    lstm_history = lstm_trainer.train(
        train_loader, val_loader, 
        n_epochs=50, 
        learning_rate=0.001,
        save_path='models/baseline_lstm.pt'
    )
    
    baselines['LSTM'] = {
        'model': lstm_wrapped,
        'trainer': lstm_trainer,
        'history': lstm_history,
        'best_val_loss': lstm_history['best_val_loss']
    }
    
    return baselines