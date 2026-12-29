"""Build graphs of image and text records with precomputed embeddings."""

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np

from edgecase.graph import Graph


def _records(values: Sequence[str], name: str) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings")
    result = list(values)
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{name} must contain nonempty strings")
    return result


def _embeddings(values: Sequence, count: int, name: str) -> np.ndarray:
    if count == 0 and len(values) == 0:
        return np.empty((0, 0), dtype=np.float32)
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError(f"{name} must have one nonempty vector per record")
    if not np.isfinite(matrix).all() or np.any(~np.any(matrix != 0, axis=1)):
        raise ValueError(f"{name} must contain finite, nonzero vectors")
    return matrix


def _caption_pairs(
    pairs: Sequence[tuple[int, int]], image_count: int, text_count: int
) -> list[tuple[int, int]]:
    result = set()
    for image, text in pairs:
        if (
            isinstance(image, bool)
            or isinstance(text, bool)
            or not isinstance(image, Integral)
            or not isinstance(text, Integral)
            or not 0 <= image < image_count
            or not 0 <= text < text_count
        ):
            raise ValueError("caption_pairs must contain valid zero-based image/text indices")
        result.add((int(image), int(text)))
    return sorted(result)


def _similarity_edges(graph: Graph, k: int, threshold: float) -> None:
    nodes = graph.get_node_df()
    types = dict(zip(nodes["id"], nodes["type"]))
    present = sorted(set(types.values()))
    relationships = {
        ("image", "image"): "IMAGE_SIMILARITY",
        ("text", "text"): "TEXT_SIMILARITY",
        ("image", "text"): "CROSS_MODAL_SIMILARITY",
    }
    edges = {}
    for source, source_type in types.items():
        for target_type in present:
            nearest = graph.vector_search(
                source, "embedding", k=k, threshold=threshold, types=target_type
            )
            for target, score in zip(nearest["id"], nearest["score"]):
                pair = tuple(sorted((source, target)))
                kind = tuple(sorted((source_type, target_type)))
                # The undirected union of each node's per-modality nearest neighbors.
                edges[pair] = {"rel": relationships[kind], "weight": float(score)}
    if edges:
        graph.add_edges([(a, b, attrs) for (a, b), attrs in sorted(edges.items())])


def from_multimodal(
    images: Sequence[str],
    texts: Sequence[str],
    image_embeddings: Sequence | np.ndarray,
    text_embeddings: Sequence | np.ndarray,
    *,
    caption_pairs: Sequence[tuple[int, int]] = (),
    k: int = 5,
    threshold: float = 0.0,
) -> Graph:
    """
    Build an undirected, weighted graph of images and text in a shared embedding space.

    Image paths or URLs and raw texts are stored as node attributes; no files are opened and
    no model is downloaded. Supply vectors from the same multimodal embedding model.

    Each record gets its own node, even when two records contain identical values. Each node
    is joined to its nearest neighbors within each available modality separately, with cosine
    similarity as the edge weight. Reciprocal neighbors become a single undirected edge.
    The original caption associations are independent of inferred similarity: a known pair
    has a HAS_CAPTION edge (weight 1), even if it also has a CROSS_MODAL_SIMILARITY edge.

    Parameters
    ----------
    images
        Image paths or URLs, in embedding row order.
    texts
        Text descriptions or other text records, in embedding row order.
    image_embeddings
        One finite, nonzero vector per image.
    text_embeddings
        One finite, nonzero vector per text, of the same dimension as image vectors.
    caption_pairs
        Known (image index, text index) associations, zero-based. Repeated pairs are
        deduplicated. No associations are inferred from row order by default.
    k
        Maximum neighbors selected per node per target modality, before taking the undirected
        union. A node may receive more than k edges. Use 0 for caption edges only.
    threshold
        Minimum cosine similarity for inferred edges, between 0 and 1 inclusive.

    Returns
    -------
    Graph
        Nodes have type "image" or "text", a zero-based record_index, and an embedding.
        Image nodes have image_uri; text nodes have text. Inferred edge types are
        IMAGE_SIMILARITY, TEXT_SIMILARITY, and CROSS_MODAL_SIMILARITY.

    Raises
    ------
    ValueError
        If records, vectors, caption indices, k or threshold are invalid.

    Notes
    -----
    Exact searches are performed using Graph.vector_search(), so construction is intended
    for small to moderate datasets; it is not an approximate nearest-neighbor index.
    Semantic similarity is model-dependent and does not establish a ground-truth relation.

    Examples
    --------
    ```{python}
    import edgecase as ec

    g = ec.from_multimodal(
        ["dog.jpg", "car.jpg"],
        ["A dog", "A car"],
        [[1, 0], [0, 1]],
        [[0.9, 0.1], [0.1, 0.9]],
        caption_pairs=[(0, 0), (1, 1)],
        k=1,
        threshold=0.5,
    )
    g.get_edge_df()
    ```
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    images, texts = _records(images, "images"), _records(texts, "texts")
    iv = _embeddings(image_embeddings, len(images), "image_embeddings")
    tv = _embeddings(text_embeddings, len(texts), "text_embeddings")
    if images and texts and iv.shape[1] != tv.shape[1]:
        raise ValueError("image and text embeddings must have the same dimension")
    pairs = _caption_pairs(caption_pairs, len(images), len(texts))

    graph = Graph(directed=False, weighted=True)
    for i, uri in enumerate(images):
        graph.add_node(f"image:{i}", type="image", image_uri=uri, record_index=i)
    for i, value in enumerate(texts):
        graph.add_node(f"text:{i}", type="text", text=value, record_index=i)
    if images:
        graph.set_node_vectors("embedding", iv, nodes=[f"image:{i}" for i in range(len(images))])
    if texts:
        graph.set_node_vectors("embedding", tv, nodes=[f"text:{i}" for i in range(len(texts))])
    if k and (images or texts):
        _similarity_edges(graph, k, float(threshold))
    if pairs:
        graph.add_edges(
            [(f"image:{i}", f"text:{j}") for i, j in pairs], rel="HAS_CAPTION", weight=1.0
        )
    return graph
