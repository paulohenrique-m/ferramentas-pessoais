"""Projeção de embeddings em 2D. Todo projetor tem fit_transform (chunks) e transform (ex.: a pergunta)."""

from __future__ import annotations

import warnings

import numpy as np


class PCAProjector:
    """PCA via SVD em numpy: rápido e determinístico, bom para uma primeira inspeção.

    É linear: as duas direções de maior variância. A distância no gráfico subestima a distância real, e a
    ``explained_variance_ratio_`` diz quanto da estrutura os dois eixos conseguem mostrar.
    """

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, matrix: np.ndarray) -> "PCAProjector":
        x = np.asarray(matrix, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2:
            raise ValueError("PCA precisa de uma matriz (n, dim) com ao menos 2 vetores")
        self.mean_ = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        # SVD devolve o sinal de cada eixo de forma arbitrária: fixa para o gráfico não "virar" entre execuções.
        signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(axis=1)])
        vt = vt * np.where(signs == 0, 1, signs)[:, None]
        k = min(self.n_components, len(vt))
        self.components_ = vt[:k]
        var = s**2
        total = var.sum()
        self.explained_variance_ratio_ = var[:k] / total if total > 0 else np.zeros(k)
        return self

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        out = (np.atleast_2d(vectors) - self.mean_) @ self.components_.T
        if out.shape[1] < self.n_components:  # poucos pontos/dimensões: completa os eixos com 0
            out = np.pad(out, ((0, 0), (0, self.n_components - out.shape[1])))
        return out

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        return self.fit(matrix).transform(matrix)


class UMAPProjector:
    """UMAP (não linear): preserva vizinhanças locais, então separa clusters melhor que o PCA.

    Usa distância do cosseno (a mesma da busca). Os eixos não têm significado e a distância entre clusters
    distantes no gráfico não é confiável; só vale a vizinhança. ``random_state`` fixo deixa o gráfico
    reproduzível (à custa de rodar em uma thread).
    """

    def __init__(self, n_neighbors: int = 15, min_dist: float = 0.1, random_state: int = 42):
        self.n_neighbors, self.min_dist, self.random_state = n_neighbors, min_dist, random_state

    def fit(self, matrix: np.ndarray) -> "UMAPProjector":
        try:
            import umap
        except ImportError as e:  # pragma: no cover - depende do ambiente
            raise RuntimeError("UMAP não instalado: pip install umap-learn") from e
        x = np.asarray(matrix, dtype=np.float32)
        if x.ndim != 2 or len(x) < 4:
            raise ValueError("UMAP precisa de uma matriz (n, dim) com ao menos 4 vetores")
        self._model = umap.UMAP(
            n_components=2,
            n_neighbors=max(2, min(self.n_neighbors, len(x) - 1)),
            min_dist=self.min_dist,
            metric="cosine",
            random_state=self.random_state,
        )
        with warnings.catch_warnings():
            # Com random_state fixo o UMAP avisa que roda em 1 thread; é a troca que escolhemos (reprodutibilidade).
            warnings.filterwarnings("ignore", message="n_jobs value .* overridden")
            self._model.fit(x)
        self.embedding_ = self._model.embedding_
        return self

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        return self._model.transform(np.atleast_2d(np.asarray(vectors, dtype=np.float32)))

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        return self.fit(matrix).embedding_


def make_projector(method: str):
    if method == "pca":
        return PCAProjector()
    if method == "umap":
        return UMAPProjector()
    raise ValueError(f"método desconhecido {method!r}; use 'pca' ou 'umap'")
