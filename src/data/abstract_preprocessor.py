from abc import ABC, abstractmethod

class BaseTextProcessor(ABC):
    """Абстрактный класс для шагов предобработки текста."""
    @abstractmethod
    def process(self, text: str) -> str:
        pass