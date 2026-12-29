"""Tests for graphs of image and text records."""

import edgecase as ec
import numpy as np
import pytest


def edge_rows(graph):
    """Express edges by label so the tests do not depend on numeric node IDs."""
    labels = dict(zip(graph.get_node_df()["id"], graph.get_node_df()["label"]))
    return [
        (frozenset((labels[e["source"]], labels[e["target"]])), e["rel"], e["weight"])
        for e in graph.get_edge_df().iter_rows(named=True)
    ]


def build(**kwargs):
    return ec.from_multimodal(
        ["dog.jpg", "car.jpg"],
        ["dog", "car"],
        [[1, 0], [0, 1]],
        [[0.9, 0.1], [0.1, 0.9]],
        **kwargs,
    )


class TestMultimodal:
    def test_nodes_and_similarity(self):
        graph = build(k=1, threshold=0.5, caption_pairs=[(0, 0)])
        nodes = graph.get_node_df()
        assert nodes["label"].to_list() == ["image:0", "image:1", "text:0", "text:1"]
        assert nodes["type"].to_list() == ["image", "image", "text", "text"]
        assert nodes["image_uri"].to_list() == ["dog.jpg", "car.jpg", None, None]
        assert nodes["text"].to_list() == [None, None, "dog", "car"]
        rows = edge_rows(graph)
        cross = [(pair, weight) for pair, rel, weight in rows if rel == "CROSS_MODAL_SIMILARITY"]
        assert {pair for pair, _ in cross} == {
            frozenset(("image:0", "text:0")), frozenset(("image:1", "text:1"))
        }
        assert len(cross) == 2  # reciprocal searches yield one edge
        assert cross[0][1] == pytest.approx(0.9 / np.sqrt(0.82), abs=1e-6)
        assert (frozenset(("image:0", "text:0")), "HAS_CAPTION", 1.0) in rows
        assert len(rows) == 3

    def test_nearest_per_modality(self):
        graph = ec.from_multimodal(
            ["a", "b"], ["c", "d"],
            [[1, 0], [1, 0]], [[0.8, 0.6], [0.8, 0.6]],
            k=1, threshold=0.5,
        )
        rows = edge_rows(graph)
        assert {rel for _, rel, _ in rows} == {
            "IMAGE_SIMILARITY", "TEXT_SIMILARITY", "CROSS_MODAL_SIMILARITY"
        }
        assert all(len(pair) == 2 for pair, _, _ in rows)
        assert len(rows) == len({(pair, rel) for pair, rel, _ in rows})

    def test_caption_only_and_duplicate_records(self):
        graph = ec.from_multimodal(
            ["a", "a"], ["x", "x"], [[1], [1]], [[1], [1]],
            caption_pairs=[(0, 1), (0, 1), (1, 0)], k=0,
        )
        assert graph.get_node_df().height == 4
        assert set(edge_rows(graph)) == {
            (frozenset(("image:0", "text:1")), "HAS_CAPTION", 1.0),
            (frozenset(("image:1", "text:0")), "HAS_CAPTION", 1.0),
        }

    def test_empty_and_single_modality(self):
        assert ec.from_multimodal([], [], [], []).get_node_df().height == 0
        graph = ec.from_multimodal([], ["one", "two"], [], [[1], [1]], k=5)
        assert len(edge_rows(graph)) == 1
        assert edge_rows(graph)[0][1] == "TEXT_SIMILARITY"
        singleton = ec.from_multimodal(["one"], [], [[1]], [], k=5)
        assert singleton.get_edge_df().height == 0

    def test_search_and_no_implicit_caption(self):
        graph = build(k=0)
        assert graph.get_edge_df().height == 0
        result = graph.vector_search([1, 0], "embedding", types="text", k=1)
        assert result["label"].to_list() == ["text:0"]

    @pytest.mark.parametrize("kwargs", [
        {"k": -1}, {"k": True}, {"k": 1.5},
        {"threshold": -0.1}, {"threshold": 1.1}, {"threshold": float("nan")},
        {"threshold": True}, {"caption_pairs": [(2, 0)]},
        {"caption_pairs": [(0, -1)]}, {"caption_pairs": [(True, 0)]},
        {"caption_pairs": [(0, 0.5)]},
    ])
    def test_invalid_options(self, kwargs):
        with pytest.raises(ValueError):
            build(**kwargs)

    @pytest.mark.parametrize("iv,tv", [
        ([[1, 0]], [[1], [1]]),
        ([[1], [1]], [[1, 0], [1, 0]]),
        ([[0, 0], [1, 0]], [[1, 0], [1, 0]]),
        ([[float("nan"), 1], [1, 0]], [[1, 0], [1, 0]]),
        ([[float("inf"), 1], [1, 0]], [[1, 0], [1, 0]]),
        ([1, 2], [[1], [1]]),
        ([[], []], [[1], [1]]),
    ])
    def test_invalid_embeddings(self, iv, tv):
        with pytest.raises(ValueError):
            ec.from_multimodal(["a", "b"], ["x", "y"], iv, tv)

    def test_invalid_records(self):
        with pytest.raises(TypeError):
            ec.from_multimodal("a", [], [[1]], [])
        with pytest.raises(ValueError):
            ec.from_multimodal([""], [], [[1]], [])

    def test_caption_edge_survives_threshold(self):
        graph = ec.from_multimodal(
            ["a"], ["x"], [[1, 0]], [[0, 1]], caption_pairs=[(0, 0)], threshold=0.9
        )
        assert edge_rows(graph) == [(frozenset(("image:0", "text:0")), "HAS_CAPTION", 1.0)]
