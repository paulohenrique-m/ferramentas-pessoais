import numpy as np
import pytest

from embed_viz import PCAProjector, plot_chunks
from embed_viz.__main__ import main
from rag_core import VectorRetriever


def test_pca_recovers_dominant_axis():
    rng = np.random.default_rng(0)
    t = rng.normal(size=200)
    data = np.c_[3 * t, 0.1 * rng.normal(size=200), 0.1 * rng.normal(size=200)]  # quase tudo no eixo x
    pca = PCAProjector().fit(data)
    assert pca.explained_variance_ratio_[0] > 0.95
    assert abs(pca.components_[0][0]) > 0.99


def test_pca_output_is_centered_and_deterministic():
    x = np.random.default_rng(1).normal(size=(30, 10))
    a, b = PCAProjector().fit_transform(x), PCAProjector().fit_transform(x)
    assert a.shape == (30, 2)
    assert np.allclose(a.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(a, b)


def test_pca_transform_projects_new_points_into_same_space():
    x = np.random.default_rng(2).normal(size=(20, 6))
    pca = PCAProjector().fit(x)
    assert np.allclose(pca.transform(x[:3]), pca.transform(x)[:3])
    assert pca.transform(x[0]).shape == (1, 2)  # vetor único também funciona


def test_pca_validates_and_pads():
    with pytest.raises(ValueError):
        PCAProjector().fit(np.ones((1, 5)))
    out = PCAProjector().fit_transform(np.array([[1.0], [2.0], [4.0]]))  # 1 dimensão: 2º eixo vira 0
    assert out.shape == (3, 2) and np.allclose(out[:, 1], 0)


def test_plot_saves_figure_with_one_color_per_document(tmp_path):
    r = VectorRetriever.from_path("examples/docs", "hash", 400, 50)
    coords = PCAProjector().fit_transform(r.matrix)
    out = tmp_path / "sub" / "pca.png"
    fig = plot_chunks(coords, r.chunks, out, annotate="id")
    assert out.exists() and out.stat().st_size > 5_000
    ax = fig.axes[0]
    assert len(ax.collections) == len({c.source for c in r.chunks})  # uma série por documento
    assert len(ax.texts) == len(r.chunks)
    with pytest.raises(ValueError):
        plot_chunks(coords[:2], r.chunks, None)
    with pytest.raises(ValueError):
        plot_chunks(coords, r.chunks, None, annotate="x")


def test_cli_writes_plot(tmp_path, capsys):
    out = tmp_path / "p.png"
    assert main(["--docs", "examples/docs", "--out", str(out)]) == 0
    assert out.exists()
    assert "variância explicada" in capsys.readouterr().out
