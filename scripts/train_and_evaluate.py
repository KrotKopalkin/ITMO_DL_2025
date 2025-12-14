import sys
import os
import argparse
import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.base_dataset import BaseDataset
from src.models.base_mlp import BaseMLP
from src.models.mlp_with_bn_dropout import MLPWithBNDropout

def main(args):
    # Load data from folds
    train_df = pd.read_csv(os.path.join(args.data_folder, 'train.csv'))
    val_df = pd.read_csv(os.path.join(args.data_folder, 'val.csv'))

    X_train = train_df.drop('Class', axis=1).values
    y_train = train_df['Class'].values
    X_val = val_df.drop('Class', axis=1).values
    y_val = val_df['Class'].values

    # Scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    train_dataset = BaseDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
    val_dataset = BaseDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float())

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize model, optimizer, and loss function
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model_name == 'BaseMLP':
        model = BaseMLP(input_size=X_train.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers)
    elif args.model_name == 'MLPWithBNDropout':
        model = MLPWithBNDropout(input_size=X_train.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers, dropout_rate=args.dropout_rate)
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")
    print(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.BCELoss()
    model.to(device)

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    f1_scores = []
    val_epochs = []

    for epoch in range(args.num_epochs):
        # Training
        model.train()
        total_loss = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels.float().unsqueeze(1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        train_loss = total_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation
        if (epoch + 1) % args.eval_every == 0:
            model.eval()
            total_val_loss = 0
            y_true = []
            y_pred = []
            with torch.no_grad():
                for features, labels in val_loader:
                    features, labels = features.to(device), labels.to(device)
                    outputs = model(features)
                    loss = criterion(outputs, labels.float().unsqueeze(1))
                    total_val_loss += loss.item()
                    
                    predicted = (outputs > 0.5).int()
                    y_true.extend(labels.cpu().numpy())
                    y_pred.extend(predicted.cpu().numpy())

            val_loss = total_val_loss / len(val_loader)
            val_losses.append(val_loss)
            
            f1 = f1_score(y_true, y_pred, average='weighted')
            f1_scores.append(f1)
            val_epochs.append(epoch)

            print(f'Epoch {epoch+1}/{args.num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, F1-score: {f1:.4f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
                torch.save(model.state_dict(), args.model_path)
                print(f'Model saved to {args.model_path}')
    
    # Plot and save loss
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    ax1.plot(train_losses, label='Train Loss')
    # Stretch validation loss
    stretched_val_losses = np.interp(np.arange(len(train_losses)), val_epochs, val_losses)
    ax1.plot(stretched_val_losses, label='Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(val_epochs, f1_scores, label='Weighted F1-score', color='green')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('F1-score')
    ax2.legend()
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.plot_path), exist_ok=True)
    plt.savefig(args.plot_path)
    print(f"Metrics plot saved to {args.plot_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train and evaluate a simple MLP model.')
    parser.add_argument('--data_folder', type=str, default='data/folds/fold_1', help='Path to the folder with pre-split data.')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth', help='Path to save the best model.')
    parser.add_argument('--plot_path', type=str, default='plots/metrics_plot.png', help='Path to save the metrics plot.')
    parser.add_argument('--model_name', type=str, default='BaseMLP', choices=['BaseMLP', 'MLPWithBNDropout'], help='The name of the model to use.')
    parser.add_argument('--batch_size', type=int, default=32, help='Input batch size for training.')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs to train.')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer.')
    parser.add_argument('--hidden_size', type=int, default=128, help='Number of neurons in the hidden layer.')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of linear layers in the model.')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='Dropout rate for the MLPWithBNDropout model.')
    parser.add_argument('--eval_every', type=int, default=1, help='Evaluate on the validation set every n epochs.')
    args = parser.parse_args()
    main(args)