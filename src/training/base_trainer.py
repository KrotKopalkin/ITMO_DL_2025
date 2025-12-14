import torch
from .abstract_trainer import AbstractTrainer
import os

class BaseTrainer(AbstractTrainer):
    """
    Base class for training and evaluating a model.
    """

    def __init__(self, model, train_loader, val_loader, test_loader, optimizer, criterion, device, model_path):
        """
        Initializes the trainer.

        Args:
            model: The PyTorch model to train.
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.
            test_loader: DataLoader for the test set.
            optimizer: The optimizer to use for training.
            criterion: The loss function.
            device: The device to train on (e.g., 'cuda' or 'cpu').
            model_path: The path to save the best model.
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.model_path = model_path
        self.model.to(self.device)

    def train_epoch(self):
        """
        Performs one epoch of training.
        """
        self.model.train()
        total_loss = 0
        for features, labels in self.train_loader:
            features, labels = features.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, labels.float().unsqueeze(1))
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def evaluate(self, data_loader):
        """
        Evaluates the model on the given data loader.
        """
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for features, labels in data_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                loss = self.criterion(outputs, labels.float().unsqueeze(1))
                total_loss += loss.item()
        return total_loss / len(data_loader)

    def train(self, num_epochs):
        """
        Runs the full training process for a given number of epochs.
        """
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_loss = self.evaluate(self.val_loader)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                torch.save(self.model.state_dict(), self.model_path)
                print(f'Model saved to {self.model_path}')

        return train_losses, val_losses
