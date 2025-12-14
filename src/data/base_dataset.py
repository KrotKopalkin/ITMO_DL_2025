import torch
from torch.utils.data import Dataset
from .abstract_dataset import AbstractDataset

class BaseDataset(Dataset, AbstractDataset):
    """
    Base class for a PyTorch dataset.
    """

    def __init__(self, features, labels):
        """
        Initializes the dataset with features and labels.

        Args:
            features (torch.Tensor): The input features.
            labels (torch.Tensor): The target labels.
        """
        self.features = features
        self.labels = labels

    def __len__(self):
        """
        Returns the total number of samples in the dataset.
        """
        return len(self.features)

    def __getitem__(self, idx):
        """
        Retrieves a sample from the dataset at the specified index.
        """
        return self.features[idx], self.labels[idx]
