from torch.utils.data import Dataset, DataLoader
import torch
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
import pandas as pd
import os

from src.data.preprocessors import LowerCaseProcessor, RegexCleanerProcessor,SpacyLemmatizationProcessor, TextProcessingPipeline, TextTokenizer

SEED = 42
pl.seed_everything(SEED)
BATCH_SIZE = 64        # Оптимальный выбор: баланс между скоростью обучения и стабильностью градиента
MAX_VOCAB_SIZE = 20000 # Ограничиваем словарь самыми частотными словами
MAX_SEQ_LEN = 200      # Обрезаем или дополняем отзывы до 200 токенов
EMBEDDING_DIM = 100
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10

class TripAdvisorDataset(Dataset):
    def __init__(self, texts, ratings, tokenizer):
        self.texts = texts
        self.ratings = ratings
        self.tokenizer = tokenizer
        
        # Рейтинги в датасете от 1 до 5. PyTorch CrossEntropyLoss ожидает классы 0..N-1.
        self.labels = torch.tensor([r - 1 for r in ratings], dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts.iloc[idx]
        encoded_text = self.tokenizer.encode(text)
        label = self.labels[idx]
        return encoded_text, label
    
class HotelReviewDataModule(pl.LightningDataModule):
    def __init__(self, data_path, batch_size=BATCH_SIZE):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        
        # КОНФИГУРАЦИЯ ПАЙПЛАЙНА:
        # Можно легко добавить SpacyLemmatizationProcessor в список ниже.
        # Пример продвинутого пайплайна:
        advanced_pipeline = TextProcessingPipeline([
            LowerCaseProcessor(),
            # RegexCleanerProcessor(pattern=r'[^a-z\s]'),
            SpacyLemmatizationProcessor()
        ])
        self.tokenizer = TextTokenizer(pipeline=advanced_pipeline)

    def setup(self, stage=None):
        # Загрузка данных
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Файл {self.data_path} не найден. Пожалуйста, скачайте его с Kaggle.")
            
        df = pd.read_csv(self.data_path)
        
        # Разделение данных: 60% Train, 20% Val, 20% Test
        # Сначала отделяем Test (20%) и временную выборку (80%)
        train_val_df, test_df = train_test_split(
            df, test_size=0.2, stratify=df['Rating'], random_state=42
        )
        
        # Затем временную выборку делим на Train (75% от 80% = 60% общей) и Val (25% от 80% = 20% общей)
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.25, stratify=train_val_df['Rating'], random_state=42
        )
        
        print(f"Dataset sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        # Строим словарь только на тренировочных данных!
        print("Построение словаря (это может занять время)...")
        self.tokenizer.build_vocab(train_df['Review'].values)
        
        self.train_dataset = TripAdvisorDataset(train_df['Review'], train_df['Rating'], self.tokenizer)
        self.val_dataset = TripAdvisorDataset(val_df['Review'], val_df['Rating'], self.tokenizer)
        self.test_dataset = TripAdvisorDataset(test_df['Review'], test_df['Rating'], self.tokenizer)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=2)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=2)
