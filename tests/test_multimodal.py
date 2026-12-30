"""Tests for from_multimodal(): graphs of images and texts from their embeddings."""

from pathlib import Path

import edgecase as ec
import numpy as np
import pytest


def edge_rows(graph):
    """The edges by label, so the tests don't depend on node IDs."""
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


def _random(seed, images=4, texts=5, dim=6):
    rng = np.random.default_rng(seed)
    iv = rng.normal(size=(images, dim)).astype(np.float32)
    tv = rng.normal(size=(texts, dim)).astype(np.float32)
    return iv, tv


def _expected(iv, tv, ks, thresholds):
    """The edges by brute force: each record's nearest of each kind, by cosine."""
    matrix = np.concatenate((iv, tv)).astype(np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    cosine = matrix @ matrix.T
    np.fill_diagonal(cosine, -np.inf)
    labels = [f"image:{i}" for i in range(len(iv))] + [f"text:{i}" for i in range(len(tv))]
    images, texts = range(len(iv)), range(len(iv), len(matrix))
    kinds = [
        ("image", images, images),
        ("text", texts, texts),
        ("cross", images, texts),
        ("cross", texts, images),
    ]
    expected = {}
    for kind, sources, targets in kinds:
        for source in sources:
            nearest = sorted(targets, key=lambda target: (-cosine[source, target], target))
            for target in nearest[: ks[kind]]:
                if cosine[source, target] >= thresholds[kind]:
                    pair = frozenset((labels[source], labels[target]))
                    expected[pair] = cosine[source, target]
    return expected


class TestFromMultimodal:
    def test_nodes_and_similarity(self):
        graph = build(k=1, threshold=0.5, caption_pairs=[(0, 0)])
        nodes = graph.get_node_df()
        assert nodes["label"].to_list() == ["image:0", "image:1", "text:0", "text:1"]
        assert nodes["type"].to_list() == ["image", "image", "text", "text"]
        assert nodes["image_uri"].to_list() == ["dog.jpg", "car.jpg", None, None]
        assert nodes["text"].to_list() == [None, None, "dog", "car"]
        assert nodes["record_index"].to_list() == [0, 1, 0, 1]
        assert not graph.is_directed() and graph.is_weighted()
        rows = edge_rows(graph)
        cross = [(pair, weight) for pair, rel, weight in rows if rel == "CROSS_MODAL_SIMILARITY"]
        assert {pair for pair, _ in cross} == {
            frozenset(("image:0", "text:0")),
            frozenset(("image:1", "text:1")),
        }
        assert len(cross) == 2  # each image and text are each other's nearest: one edge
        assert cross[0][1] == pytest.approx(0.9 / np.sqrt(0.82), abs=1e-6)
        assert (frozenset(("image:0", "text:0")), "HAS_CAPTION", 1.0) in rows
        assert len(rows) == 3

    def test_nearest_per_modality(self):
        graph = ec.from_multimodal(
            ["a", "b"],
            ["c", "d"],
            [[1, 0], [1, 0]],
            [[0.8, 0.6], [0.8, 0.6]],
            k=1,
            threshold=0.5,
        )
        rows = edge_rows(graph)
        assert {rel for _, rel, _ in rows} == {
            "IMAGE_SIMILARITY",
            "TEXT_SIMILARITY",
            "CROSS_MODAL_SIMILARITY",
        }
        assert len(rows) == len({(pair, rel) for pair, rel, _ in rows})

    def test_caption_only_and_duplicate_records(self):
        graph = ec.from_multimodal(
            ["a", "a"],
            ["x", "x"],
            [[1], [1]],
            [[1], [1]],
            caption_pairs=[(0, 1), (0, 1), (1, 0)],
            k=0,
        )
        assert graph.get_node_df().height == 4
        assert set(edge_rows(graph)) == {
            (frozenset(("image:0", "text:1")), "HAS_CAPTION", 1.0),
            (frozenset(("image:1", "text:0")), "HAS_CAPTION", 1.0),
        }

    def test_a_caption_runs_beside_a_cross_modal_edge(self):
        graph = build(k=1, caption_pairs=[(0, 0)])
        pair = frozenset(("image:0", "text:0"))
        assert {rel for p, rel, _ in edge_rows(graph) if p == pair} == {
            "CROSS_MODAL_SIMILARITY",
            "HAS_CAPTION",
        }

    def test_empty_and_single_modality(self):
        assert ec.from_multimodal([], [], [], []).get_node_df().height == 0
        graph = ec.from_multimodal([], ["one", "two"], [], [[1], [1]], k=5)
        assert [rel for _, rel, _ in edge_rows(graph)] == ["TEXT_SIMILARITY"]
        singleton = ec.from_multimodal(["one"], [], [[1]], [], k=5)
        assert singleton.get_edge_df().height == 0

    def test_search_and_no_implicit_caption(self):
        graph = build(k=0)
        assert graph.get_edge_df().height == 0
        result = graph.vector_search([1, 0], "embedding", types="text", k=1)
        assert result["label"].to_list() == ["text:0"]

    def test_caption_edge_survives_threshold(self):
        graph = ec.from_multimodal(
            ["a"], ["x"], [[1, 0]], [[0, 1]], caption_pairs=[(0, 0)], threshold=0.9
        )
        assert edge_rows(graph) == [(frozenset(("image:0", "text:0")), "HAS_CAPTION", 1.0)]

    def test_negative_thresholds(self):
        # Opposite vectors score -1, so only a threshold of -1 joins them
        args = (["a"], ["x"], [[1, 0]], [[-1, 0]])
        assert ec.from_multimodal(*args, threshold=-0.5).count_edges() == 0
        assert ec.from_multimodal(*args, threshold=-1).count_edges() == 1

    @pytest.mark.parametrize("seed", range(5))
    def test_exact_neighbors_against_independent_cosine(self, seed):
        iv, tv = _random(seed)
        graph = ec.from_multimodal(
            [f"image {i}" for i in range(len(iv))],
            [f"text {i}" for i in range(len(tv))],
            iv,
            tv,
            k=2,
            threshold=0.1,
        )
        kinds = ["image", "text", "cross"]
        expected = _expected(iv, tv, dict.fromkeys(kinds, 2), dict.fromkeys(kinds, 0.1))
        actual = {pair: weight for pair, _, weight in edge_rows(graph)}
        assert set(actual) == set(expected)
        assert len(actual) == graph.get_edge_df().height
        for pair in expected:
            assert actual[pair] == pytest.approx(expected[pair], abs=1e-6)

    @pytest.mark.parametrize("seed", range(3))
    def test_k_and_threshold_by_kind(self, seed):
        iv, tv = _random(seed, images=6, texts=7)
        k = {"image": 1, "cross": 3}
        threshold = {"text": 0.2, "cross": -0.3}
        graph = ec.from_multimodal(
            [f"i{i}" for i in range(6)],
            [f"t{i}" for i in range(7)],
            iv,
            tv,
            k=k,
            threshold=threshold,
        )
        expected = _expected(
            iv, tv, {"image": 1, "text": 5, "cross": 3}, {"image": 0.0, "text": 0.2, "cross": -0.3}
        )
        actual = {pair: weight for pair, _, weight in edge_rows(graph)}
        assert set(actual) == set(expected)
        rels = {rel for _, rel, _ in edge_rows(graph)}
        assert rels <= {"IMAGE_SIMILARITY", "TEXT_SIMILARITY", "CROSS_MODAL_SIMILARITY"}

    def test_k_zero_for_a_kind(self):
        graph = build(k={"cross": 0}, threshold=-1)
        assert {rel for _, rel, _ in edge_rows(graph)} == {"IMAGE_SIMILARITY", "TEXT_SIMILARITY"}

    def test_one_step(self):
        graph = build(k={"cross": 1}, caption_pairs=[(0, 0)])
        assert len(graph.steps) == 1
        step = graph.steps[0]
        assert step.method == "from_multimodal"
        assert step.code == (
            "from_multimodal(['dog.jpg', 'car.jpg'], ['dog', 'car'], [[1, 0], [0, 1]], "
            "[[0.9, 0.1], [0.1, 0.9]], caption_pairs=[(0, 0)], k={'cross': 1})"
        )
        assert len(step.delta.nodes_added) == 4

    def test_numpy_and_path_inputs(self):
        graph = ec.from_multimodal(
            [Path("pictures") / "dog.jpg", "car.jpg"],
            np.array(["dog", "car"]),
            np.array([[1, 0], [0, 1]], dtype=np.float64),
            [[0.9, 0.1], [0.1, 0.9]],
            caption_pairs=[(np.int64(0), np.int64(0))],
            k=np.int64(1),
            threshold=np.float32(0.5),
        )
        nodes = graph.get_node_df()
        assert nodes["image_uri"].to_list()[0] == str(Path("pictures") / "dog.jpg")
        assert nodes["text"].to_list()[2:] == ["dog", "car"]
        assert graph.count_edges() == 3

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"k": -1},
            {"k": True},
            {"k": 1.5},
            {"k": {"cross": -1}},
            {"k": {"images": 1}},
            {"threshold": -1.1},
            {"threshold": 1.1},
            {"threshold": float("nan")},
            {"threshold": {"text": 2}},
            {"threshold": {"crossmodal": 0.5}},
            {"caption_pairs": [(2, 0)]},
            {"caption_pairs": [(0, -1)]},
        ],
    )
    def test_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            build(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"threshold": True},
            {"threshold": "0.5"},
            {"threshold": {"cross": None}},
            {"caption_pairs": [(True, 0)]},
            {"caption_pairs": [(0, 0.5)]},
            {"caption_pairs": [0]},
            {"caption_pairs": [(0, 0, 0)]},
        ],
    )
    def test_invalid_types(self, kwargs):
        with pytest.raises(TypeError):
            build(**kwargs)

    @pytest.mark.parametrize(
        "iv,tv",
        [
            ([[1, 0]], [[1], [1]]),
            ([[1], [1]], [[1, 0], [1, 0]]),
            ([[0, 0], [1, 0]], [[1, 0], [1, 0]]),
            ([[float("nan"), 1], [1, 0]], [[1, 0], [1, 0]]),
            ([[float("inf"), 1], [1, 0]], [[1, 0], [1, 0]]),
            ([1, 2], [[1], [1]]),
            ([[], []], [[1], [1]]),
        ],
    )
    def test_invalid_embeddings(self, iv, tv):
        with pytest.raises(ValueError):
            ec.from_multimodal(["a", "b"], ["x", "y"], iv, tv)

    def test_invalid_records(self):
        with pytest.raises(TypeError, match="images= must be a list"):
            ec.from_multimodal("a", [], [[1]], [])
        with pytest.raises(TypeError, match=r"texts\[0\] must be a string"):
            ec.from_multimodal([], [Path("x")], [], [[1]])
        with pytest.raises(ValueError, match=r"images\[0\] is empty"):
            ec.from_multimodal([""], [], [[1]], [])
        with pytest.raises(TypeError, match="matrix of numbers"):
            ec.from_multimodal(["a"], [], [["one"]], [])
