from abc import ABC, abstractmethod
import torch.nn as nn

class AbstractModel(nn.Module, ABC):
    """
    Abstract base class for PyTorch models.
    """
    def __init__(self):
        super(AbstractModel, self).__init__()

    @abstractmethod
    def forward(self, x):
        """
        Defines the forward pass of the model.
        """
        pass
