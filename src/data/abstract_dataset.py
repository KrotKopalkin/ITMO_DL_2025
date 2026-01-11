from abc import ABC, abstractmethod

class AbstractDataset(ABC):
    """
    Abstract base class for creating datasets.
    """

    @abstractmethod
    def __len__(self):
        """
        Returns the total number of samples in the dataset.
        """
        pass

    @abstractmethod
    def __getitem__(self, idx):
        """
        Retrieves a sample from the dataset at the specified index.
        """
        pass
    