import sys
import os
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.data.base_dataset import BaseDataset
from src.models.base_mlp import BaseMLP
from src.models.mlp_with_bn_dropout import MLPWithBNDropout
from src.training.base_trainer import BaseTrainer
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main(args):
    # Load data from folds
    train_df = pd.read_csv(os.path.join(args.data_folder, 'train.csv'))
    val_df = pd.read_csv(os.path.join(args.data_folder, 'val.csv'))
    test_df = pd.read_csv(os.path.join(args.data_folder, 'test.csv'))

    X_train = train_df.drop('Class', axis=1).values
    y_train = train_df['Class'].values
    X_val = val_df.drop('Class', axis=1).values
    y_val = val_df['Class'].values
    X_test = test_df.drop('Class', axis=1).values
    y_test = test_df['Class'].values

    # Scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    train_dataset = BaseDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
    val_dataset = BaseDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float())
    test_dataset = BaseDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).float())

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize model, optimizer, and loss function
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model_name == 'BaseMLP':
        model = BaseMLP(input_size=X_train.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers)
    elif args.model_name == 'MLPWithBNDropout':
        model = MLPWithBNDropout(input_size=X_train.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers, dropout_rate=args.dropout_rate)
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.BCELoss()

    # Initialize and run trainer
    trainer = BaseTrainer(model, train_loader, val_loader, test_loader, optimizer, criterion, device, args.model_path)
    trainer.train(num_epochs=args.num_epochs)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a simple MLP model.')
    parser.add_argument('--data_folder', type=str, default='data/folds/fold_1', help='Path to the folder with pre-split data.')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth', help='Path to save the best model.')
    parser.add_argument('--model_name', type=str, default='BaseMLP', choices=['BaseMLP', 'MLPWithBNDropout'], help='The name of the model to use.')
    parser.add_argument('--batch_size', type=int, default=32, help='Input batch size for training.')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs to train.')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer.')
    parser.add_argument('--hidden_size', type=int, default=128, help='Number of neurons in the hidden layer.')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of linear layers in the model.')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='Dropout rate for the MLPWithBNDropout model.')
    args = parser.parse_args()
    main(args)
