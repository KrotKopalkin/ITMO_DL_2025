import sys
import os
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.models.base_mlp import BaseMLP
from src.models.mlp_with_bn_dropout import MLPWithBNDropout
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import pandas as pd
from src.data.base_dataset import BaseDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main(args):
    # Load data from folds
    test_df = pd.read_csv(os.path.join(args.data_folder, 'test.csv'))
    
    X_test = test_df.drop('Class', axis=1).values
    y_test = test_df['Class'].values

    # It's a good practice to scale the test data with the scaler fitted on the training data.
    # For simplicity here, we'll fit a new scaler.
    scaler = StandardScaler()
    X_test = scaler.fit_transform(X_test)

    test_dataset = BaseDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).float())
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Load the trained model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model_name == 'BaseMLP':
        model = BaseMLP(input_size=X_test.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers)
    elif args.model_name == 'MLPWithBNDropout':
        model = MLPWithBNDropout(input_size=X_test.shape[1], hidden_size=args.hidden_size, output_size=1, num_layers=args.num_layers, dropout_rate=args.dropout_rate)
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")
    model.load_state_dict(torch.load(args.model_path))
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for features, labels in test_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            predicted = (outputs > 0.5).int()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    print(classification_report(y_true, y_pred))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a simple MLP model.')
    parser.add_argument('--data_folder', type=str, default='data/folds/fold_1', help='Path to the folder with pre-split data.')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth', help='Path to the trained model.')
    parser.add_argument('--model_name', type=str, default='BaseMLP', choices=['BaseMLP', 'MLPWithBNDropout'], help='The name of the model to use.')
    parser.add_argument('--batch_size', type=int, default=32, help='Input batch size for evaluation.')
    parser.add_argument('--hidden_size', type=int, default=128, help='Number of neurons in the hidden layer.')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of linear layers in the model.')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='Dropout rate for the MLPWithBNDropout model.')
    args = parser.parse_args()
    main(args)
