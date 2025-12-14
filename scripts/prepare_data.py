import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import os

def prepare_data(args):
    """
    Loads the data, splits it into train, validation, and test sets,
    and saves them to the specified output folder.
    """
    # Create output directory
    os.makedirs(args.output_folder, exist_ok=True)

    # Load data
    df = pd.read_csv(args.data_path)
    df = df.drop_duplicates(df.columns[:-1])
    # Split data
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=args.test_size + args.val_size, random_state=args.random_state, stratify=y
    )

    val_size_relative = args.val_size / (args.test_size + args.val_size)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - val_size_relative, random_state=args.random_state, stratify=y_temp
    )

    # Combine features and labels for saving
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    # Save data
    train_df.to_csv(os.path.join(args.output_folder, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(args.output_folder, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(args.output_folder, 'test.csv'), index=False)

    print(f"Data prepared and saved in '{args.output_folder}'")
    print(f"Train set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare data by splitting into train, validation, and test sets.')
    parser.add_argument('--data_path', type=str, default='data/cybersequrity.csv', help='Path to the raw data file.')
    parser.add_argument('--output_folder', type=str, default='data/folds/fold_1', help='Folder to save the split datasets.')
    parser.add_argument('--test_size', type=float, default=0.2, help='Proportion of the dataset to include in the test split.')
    parser.add_argument('--val_size', type=float, default=0.2, help='Proportion of the dataset to include in the validation split.')
    parser.add_argument('--random_state', type=int, default=42, help='Random state for reproducibility.')

    args = parser.parse_args()
    prepare_data(args)
