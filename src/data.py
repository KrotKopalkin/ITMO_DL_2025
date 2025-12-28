import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST as TorchFashionMNIST

class FashionMNISTDataModule(pl.LightningDataModule):
    """
    DataModule для датасета FashionMNIST.
    Отвечает за загрузку, предобработку и создание DataLoader'ов.
    """
    def __init__(self, data_dir: str = "./data", batch_size: int = 64, num_workers: int = 4):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            # Нормализация для одного канала
            transforms.Normalize((0.5,), (0.5,))
        ])
        self.num_classes = 10

    def prepare_data(self):
        """
        Загрузка датасета. Вызывается на одном GPU/CPU.
        """
        TorchFashionMNIST(self.data_dir, train=True, download=True)
        TorchFashionMNIST(self.data_dir, train=False, download=True)

    def setup(self, stage: str = None):
        """
        Разбиение на train/val/test. Вызывается на каждом GPU/CPU.
        """
        if stage == "fit" or stage is None:
            mnist_full = TorchFashionMNIST(self.data_dir, train=True, transform=self.transform)
            self.mnist_train, self.mnist_val = random_split(mnist_full, [55000, 5000])
        if stage == "test" or stage is None:
            self.mnist_test = TorchFashionMNIST(self.data_dir, train=False, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.mnist_train, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.mnist_val, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.mnist_test, batch_size=self.batch_size, num_workers=self.num_workers)
