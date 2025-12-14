from .abstract_model import AbstractModel
import torch.nn as nn

class MLPWithBNDropout(AbstractModel):
    """
    A Multi-Layer Perceptron model with BatchNorm1d and Dropout.
    """

    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout_rate=0.5):
        """
        Initializes the MLP model.

        Args:
            input_size (int): The number of input features.
            hidden_size (int): The number of neurons in the hidden layer.
            output_size (int): The number of output units.
            num_layers (int): The number of linear layers.
            dropout_rate (float): The dropout rate.
        """
        super(MLPWithBNDropout, self).__init__()
        
        layers = []
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.BatchNorm1d(hidden_size))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(hidden_size, output_size))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Defines the forward pass of the MLP.
        """
        return self.network(x)
