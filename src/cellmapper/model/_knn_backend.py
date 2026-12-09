"""Strategy wrappers for different k-NN backends."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import sklearn.neighbors

from cellmapper.check import check_deps


class _KNNBackend(ABC):
    """Abstract interface for a k-NN search backend."""

    @abstractmethod
    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ): ...

    @abstractmethod
    def fit(self, data: np.ndarray) -> None:
        """Build any index or data structure on `data`."""
        ...

    @abstractmethod
    def query(self, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:  # (distances, indices)
        """Return (distances, indices) of the k nearest neighbors of `points`."""
        ...


class _SklearnBackend(_KNNBackend):
    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ):
        self._nn = sklearn.neighbors.NearestNeighbors(n_neighbors=n_neighbors, metric=metric, **kwargs)

    def fit(self, data: np.ndarray) -> None:
        self._nn.fit(data)

    def query(self, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        distances, indices = self._nn.kneighbors(points, n_neighbors=k)
        return distances, indices


class _FaissCpuBackend(_KNNBackend):
    _dependency = "faiss-cpu"

    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ):
        if metric not in {"euclidean", "l2", "cosine"}:
            raise ValueError(f"Unsupported FAISS distance metric {metric!r}. Use 'euclidean', 'l2', or 'cosine'.")
        check_deps(self._dependency)
        import faiss

        self.faiss = faiss
        self._metric = metric
        self._index = None

    def _prepare_vectors(self, data: np.ndarray) -> np.ndarray:
        vectors = np.array(data, dtype=np.float32, order="C", copy=True)
        if self._metric == "cosine":
            self.faiss.normalize_L2(vectors)
        return vectors

    def _make_index(self, dims: int):
        if self._metric == "cosine":
            return self.faiss.IndexFlatIP(dims)
        return self.faiss.IndexFlatL2(dims)

    def fit(self, data: np.ndarray) -> None:
        index = self._make_index(data.shape[1])
        index.add(self._prepare_vectors(data))
        self._index = index

    def query(self, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        distances, indices = self._index.search(self._prepare_vectors(points), k)
        if self._metric == "cosine":
            return np.clip(1.0 - distances, 0.0, 2.0), indices
        # IndexFlatL2 returns squared L2 distances; clamp tiny negative float32
        # rounding artifacts before taking the square root.
        return np.sqrt(np.maximum(distances, 0.0)), indices


class _FaissGpuBackend(_FaissCpuBackend):
    _dependency = "faiss-gpu"

    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ):
        super().__init__(n_neighbors, metric, random_state, **kwargs)
        self.res = self.faiss.StandardGpuResources()

    def _make_index(self, dims: int):
        return self.faiss.index_cpu_to_gpu(self.res, 0, super()._make_index(dims))


def _batched_query(
    backend: "_KNNBackend",
    points: np.ndarray,
    k: int,
    batch_size: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Query a k-NN backend in batches to avoid memory issues.

    Parameters
    ----------
    backend
        The k-NN backend to query.
    points
        Query points.
    k
        Number of neighbors to query.
    batch_size
        Number of query points per batch. If None, no batching is applied.

    Returns
    -------
    Tuple of (distances, indices) arrays.
    """
    n_points = points.shape[0]

    if batch_size is None or n_points <= batch_size:
        return backend.query(points, k)

    all_distances = []
    all_indices = []

    for start in range(0, n_points, batch_size):
        end = min(start + batch_size, n_points)
        batch = points[start:end]
        dist, idx = backend.query(batch, k)
        all_distances.append(dist)
        all_indices.append(idx)

    return np.vstack(all_distances), np.vstack(all_indices)


class _RapidsBackend(_KNNBackend):
    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ):
        check_deps("cuml")
        import cuml as cm

        check_deps("cupy")
        import cupy as cp

        self.cm = cm
        self.cp = cp
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.kwargs = kwargs
        self._nn = None

    def fit(self, data: np.ndarray) -> None:
        data_gpu = self.cp.asarray(data)
        self._nn = self.cm.neighbors.NearestNeighbors(
            n_neighbors=self.n_neighbors,
            output_type="numpy",
            metric=self.metric,
            **self.kwargs,
        ).fit(data_gpu)

    def query(self, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        points_gpu = self.cp.asarray(points)
        distances, indices = self._nn.kneighbors(points_gpu)
        # Free GPU memory
        del points_gpu
        self.cp.get_default_memory_pool().free_all_blocks()
        return distances, indices


class _PyNNDescentBackend(_KNNBackend):
    def __init__(
        self,
        n_neighbors: int,
        metric: str,
        random_state: int = 0,
        **kwargs: Any,
    ):
        check_deps("pynndescent")
        from pynndescent import NNDescent

        self.NNDescent = NNDescent
        self.metric = metric
        self.random_state = random_state
        self.kwargs = kwargs
        self._index = None

    def fit(self, data: np.ndarray) -> None:
        params = self.kwargs.copy()
        if "n_jobs" not in params:
            params["n_jobs"] = -1
        if "n_trees" not in params:
            params["n_trees"] = min(64, 5 + round(data.shape[0] ** 0.5 / 20.0))
        if "n_iters" not in params:
            params["n_iters"] = max(5, round(np.log2(data.shape[0])))
        self._index = self.NNDescent(data, metric=self.metric, random_state=self.random_state, **params)

    def query(self, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        # NNDescent.query returns (indices, distances)
        indices, distances = self._index.query(points, k=k)
        return distances, indices


_BACKENDS = {
    "sklearn": _SklearnBackend,
    "faiss-cpu": _FaissCpuBackend,
    "faiss-gpu": _FaissGpuBackend,
    "rapids": _RapidsBackend,
    "pynndescent": _PyNNDescentBackend,
}


def get_backend(knn_method: str, n_neighbors: int, metric: str, random_state: int = 0, **kwargs: Any) -> _KNNBackend:
    """Factory to get a configured KNN backend."""
    try:
        backend_cls = _BACKENDS[knn_method]
    except KeyError:
        raise ValueError(f"Unknown method: {knn_method}. Supported methods: {list(_BACKENDS)}") from KeyError
    return backend_cls(n_neighbors=n_neighbors, metric=metric, random_state=random_state, **kwargs)
