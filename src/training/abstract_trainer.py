from abc import ABC, abstractmethod

class AbstractTrainer(ABC):
    """
    Abstract base class for model trainers.
    """

    @abstractmethod
    def train(self):
        """
        Runs the training process.
        """
        pass

    @abstractmethod
    def evaluate(self):
        """
        Runs the evaluation process.
        """
        pass
