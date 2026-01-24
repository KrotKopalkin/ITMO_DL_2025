import hdbscan
from sklearn.cluster import KMeans

import numpy as np

from src.base import BaseTagClusterer

class HDBSCANClusterer(BaseTagClusterer):
    """
    Реализация кластеризатора на основе алгоритма HDBSCAN.
    HDBSCAN отлично подходит для данных с неизвестной структурой кластеров
    и способен определять точки как шум.
    """
    def __init__(self, 
                 min_cluster_size: int = 10,
                 max_cluster_size: int = 0, 
                 min_samples: int = None, 
                 metric: str = 'cosine'):
        """
        Инициализирует кластеризатор HDBSCAN.

        Args:
            min_cluster_size (int): Минимальное количество точек в группе,
                чтобы она считалась кластером.
            max_cluster_size (int): Максимальный размер кластера. Можеть быть 0, если нет ограничения
            min_samples (int): Определяет, насколько консервативно будет
                работать алгоритм. Большие значения приводят к большему
                количеству шума. Если None, то равен min_cluster_size.
            metric (str): Метрика для вычисления расстояний между точками.
                Для эмбеддингов рекомендуется 'cosine'.
        """
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            gen_min_span_tree=True,
            algorithm='generic',
            max_cluster_size = max_cluster_size
        )

    def cluster_tags(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Кластеризует эмбеддинги и возвращает массив меток кластеров.

        Каждый элемент в возвращаемом массиве соответствует тегу из входного
        массива эмбеддингов. Значение - это ID кластера, к которому
        принадлежит тег. Метка -1 означает, что тег является шумом.

        Args:
            embeddings (np.ndarray): Эмбеддинги для кластеризации.

        Returns:
            np.ndarray: Одномерный массив с метками кластеров для каждого тега.
        """
        print(f"Кластеризация {embeddings.shape[0]} тегов с помощью HDBSCAN...")
        labels = self.clusterer.fit_predict(embeddings.astype(np.float64))
        
        # Определяем количество найденных кластеров (исключая шум -1)
        unique_labels = set(labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)

        print(f"Найдено {len(unique_labels)} кластеров. Точек шума: {np.sum(labels == -1)}")

        return labels

class KMeansClusterer(BaseTagClusterer):
    """
    Реализация кластеризатора на основе алгоритма K-Means.
    
    K-Means отлично подходит для случаев, когда количество кластеров (k)
    заранее известно. Алгоритм разделяет данные на k кластеров, минимизируя
    сумму квадратов расстояний от точек до центроидов их кластеров.
    """
    def __init__(self,
                 n_clusters: int = 8,
                 random_state: int = 42,
                 n_init: int = 10):
        """
        Инициализирует кластеризатор K-Means.

        Args:
            n_clusters (int): Желаемое количество кластеров.
            random_state (int): Сид для генератора случайных чисел,
                                обеспечивающий воспроизводимость результатов.
            n_init (int): Количество запусков алгоритма с разными начальными
                          центроидами. Выбирается лучший результат.
        """
        self.n_clusters = n_clusters
        self.clusterer = KMeans(
            n_clusters=self.n_clusters,
            random_state=random_state,
            n_init=n_init
        )

    def cluster_tags(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Кластеризует эмбеддинги и возвращает массив меток кластеров.

        Каждый элемент в возвращаемом массиве соответствует эмбеддингу из
        входного массива. Значение — это ID кластера (от 0 до n_clusters-1),
        к которому принадлежит эмбеддинг. В отличие от HDBSCAN, K-Means
        не определяет точки как шум.

        Args:
            embeddings (np.ndarray): Эмбеддинги для кластеризации.

        Returns:
            np.ndarray: Одномерный массив с метками кластеров для каждого эмбеддинга.
        """
        print(f"Кластеризация {embeddings.shape[0]} тегов в {self.n_clusters} кластеров с помощью K-Means...")
        labels = self.clusterer.fit_predict(embeddings)
        print(f"Кластеризация завершена. Теги успешно распределены по {self.n_clusters} кластерам.")

        return labels
