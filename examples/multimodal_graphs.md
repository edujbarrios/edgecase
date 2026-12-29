# Multimodal image-text graphs

`edgecase.from_multimodal()` turns image references and text records into a weighted,
undirected graph. It accepts precomputed embeddings from a shared image-text embedding
space (for example CLIP or SigLIP), without taking a dependency on an embedding model.

## Example: inspecting caption alignment

This runnable example uses illustrative vectors instead of downloading images or model
weights. The second image's annotated caption is intentionally inconsistent with its
embedding.

```python
import edgecase as ec

graph = ec.from_multimodal(
    images=["dog.jpg", "bicycle.jpg"],
    texts=["A dog in a park", "A bicycle on a street"],
    image_embeddings=[[1, 0], [0, 1]],
    text_embeddings=[[0.98, 0.02], [0.02, 0.98]],
    caption_pairs=[(0, 0), (1, 0)],
    k=1,
    threshold=0.5,
)

print(graph.get_node_df())
print(graph.get_edge_df())

for index in range(2):
    print(graph.vector_search(
        f"image:{index}", "embedding", types="text", k=1
    ))

graph.plot(color_by="type", edge_color_by="rel")
```

The nearest text for the bicycle differs from its annotated caption. This is a candidate
for human review, not proof of a labeling error. It also shows why the graph keeps known
caption relationships separate from inferred similarity relationships.

## Graph representation

- Image nodes store `image_uri`, text nodes store `text`, and both store `record_index`
  and `embedding`.
- `HAS_CAPTION` preserves explicit original pairs; it has weight 1.
- `IMAGE_SIMILARITY`, `TEXT_SIMILARITY`, and `CROSS_MODAL_SIMILARITY` hold cosine scores.
- Each node selects up to k neighbors per target modality; their undirected union can give
  some nodes more than k incident edges. Use threshold to exclude weak similarities.
- Known and inferred relations can be parallel edges. For analyses sensitive to multiple
  edges or different weight semantics, select the relevant relation first.

The graph supports existing EdgeCase operations such as neighborhood exploration, community
detection, and vector search for multimodal retrieval. With a real embedding model, obtain
both image and text vectors from the same model and preprocessing pipeline; use a threshold
calibrated against the dataset, not a universal score. Exact vector searches are intended
for small to moderate datasets, and image content is referenced rather than embedded in
the graph visualization. No external files or image model are needed to run this example.
