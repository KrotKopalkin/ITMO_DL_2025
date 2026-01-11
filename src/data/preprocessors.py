import re
from typing import Set, List, Optional
from collections import Counter
import torch


from src.data.abstract_preprocessor import BaseTextProcessor

BATCH_SIZE = 64        # Оптимальный выбор: баланс между скоростью обучения и стабильностью градиента
MAX_VOCAB_SIZE = 20000 # Ограничиваем словарь самыми частотными словами
MAX_SEQ_LEN = 200      # Обрезаем или дополняем отзывы до 200 токенов
EMBEDDING_DIM = 100
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10

class LowerCaseProcessor(BaseTextProcessor):
    """Приводит текст к нижнему регистру."""
    def process(self, text: str) -> str:
        return str(text).lower()

class RegexCleanerProcessor(BaseTextProcessor):
    """Оставляет только символы, соответствующие паттерну (по умолчанию буквы и пробелы)."""
    def __init__(self, pattern: str = r'[^a-z\s]'):
        self.pattern = pattern

    def process(self, text: str) -> str:
        return re.sub(self.pattern, '', text)

class StopWordRemovalProcessor(BaseTextProcessor):
    """Удаляет стоп-слова из текста."""
    def __init__(self, stop_words: Set[str]):
        self.stop_words = stop_words

    def process(self, text: str) -> str:
        words = text.split()
        filtered_words = [w for w in words if w not in self.stop_words]
        return ' '.join(filtered_words)

class SpacyLemmatizationProcessor(BaseTextProcessor):
    """
    Проводит лемматизацию с использованием Spacy.
    Это более продвинутый метод, чем стемминг, так как он учитывает контекст и часть речи.
    """
    def __init__(self, model_name: str = "en_core_web_sm"):
        try:
            import spacy
        except ImportError:
            raise ImportError("Для лемматизации установите spacy: pip install spacy")
        
        # Проверяем наличие модели и скачиваем, если её нет
        if not spacy.util.is_package(model_name):
            print(f"Модель {model_name} не найдена. Скачивание...")
            spacy.cli.download(model_name)
            
        # Загружаем модель, отключаем ненужные компоненты (parser, ner) для ускорения
        self.nlp = spacy.load(model_name, disable=['parser', 'ner'])

    def process(self, text: str) -> str:
        # spacy.nlp(text) создает документ с токенами
        doc = self.nlp(text)
        # .lemma_ возвращает начальную форму слова
        # .is_space проверяет, не является ли токен пробелом
        lemmatized_tokens = [token.lemma_ for token in doc if not token.is_space]
        return " ".join(lemmatized_tokens)
    
class TextProcessingPipeline(BaseTextProcessor):
    """Пайплайн, выполняющий последовательность процессоров."""
    def __init__(self, processors: List[BaseTextProcessor]):
        self.processors = processors

    def process(self, text: str) -> str:
        for p in self.processors:
            text = p.process(text)
        return text

class TextTokenizer:
    """
    Класс, отвечающий за полный цикл подготовки текста:
    1. Очистка (с помощью Pipeline).
    2. Построение словаря.
    3. Кодирование (Text -> Indices).
    """
    def __init__(self, pipeline: Optional[BaseTextProcessor] = None, 
                 max_vocab_size=MAX_VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN):
        self.max_vocab_size = max_vocab_size
        self.max_seq_len = max_seq_len
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.word2idx = self.vocab
        
        # Если пайплайн не передан, используем стандартный
        if pipeline is None:
            self.pipeline = TextProcessingPipeline([
                LowerCaseProcessor(),
                RegexCleanerProcessor() # Оставляет только буквы
            ])
        else:
            self.pipeline = pipeline
        
    def clean_text(self, text):
        return self.pipeline.process(text)

    def build_vocab(self, texts):
        # Подсчет частотности слов
        all_words = []
        for text in texts:
            clean = self.clean_text(text)
            all_words.extend(clean.split())
        
        counter = Counter(all_words)
        most_common = counter.most_common(self.max_vocab_size - 2) # -2 для PAD и UNK
        
        # Заполняем словарь
        for idx, (word, _) in enumerate(most_common, start=2):
            self.vocab[word] = idx
            
    def encode(self, text):
        clean = self.clean_text(text)
        words = clean.split()
        
        # Токенизация
        indices = [self.vocab.get(w, self.vocab["<UNK>"]) for w in words]
        
        # Паддинг / Обрезка
        if len(indices) < self.max_seq_len:
            indices += [self.vocab["<PAD>"]] * (self.max_seq_len - len(indices))
        else:
            indices = indices[:self.max_seq_len]
            
        return torch.tensor(indices, dtype=torch.long)
