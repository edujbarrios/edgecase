# Caption alignment benchmark (experimental)

This experiment evaluates one concrete use of the multimodal graph: ranking potentially
misaligned image-caption pairs for manual review. It does **not** assume graph augmentation
outperforms a direct embedding similarity baseline.

## Setup

Install the fork from the feature branch with its Rust toolchain, following CONTRIBUTING.md.
For the real-data example only, install optional model/data libraries in that environment:

```bash
pip install "torch>=2.6" "transformers>=4.50,<5" "datasets>=3,<5" pillow
```

This does not change EdgeCase's dependencies.

## Run with Flickr8k and CLIP

The script reads a sample from the Flickr8k test split hosted in
[jxie/flickr8k](https://huggingface.co/datasets/jxie/flickr8k), uses its first caption per image,
and embeds both modalities with
[CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32).
Review the dataset and model terms before downloading. Images are not copied into this repository.
The first run downloads model weights and accesses the dataset over the network.

```bash
python examples/multimodal_caption_benchmark.py \
    --source flickr8k --backend edgecase --count 128 --seed 42 \
    --k 5 --corruption 0.2 --threshold 0.1 --graph-weight 0.25 \
    --output caption_metrics.json --plot caption_graph.svg
```

The optional SVG uses the library's existing network rendering and displays node and relation
types, not image thumbnails. For archival reproducibility, pass immutable Hugging Face model
and dataset commit revisions with `--model-revision` and `--dataset-revision`; the defaults
track the main revisions.

## Protocol

1. Preserve the original pairing (one caption per image).
2. Rotate a seeded random subset of captions, preserving the number of images and captions.
   Each selected image is assigned a different original caption index.
3. Build the graph, including the observed (partly corrupted) caption edges and separately
   inferred image, text and cross-modal edges. No original pairing labels are used to score.
4. Baseline risk = 1 minus the observed pair's cosine similarity.
5. Graph-augmented risk = baseline risk + 0.25 times neighborhood disagreement: among the
   image's positive-weight visual neighbors, the similarity-weighted fraction whose observed
   captions are not linked to the image's observed caption by a text-similarity edge.
   Images without positive visual edges retain their baseline score.
6. Evaluate average precision and precision/recall at a review budget equal to the injected
   count (an oracle budget used only for evaluation). Average precision handles tied scores
   as groups; ties at the review boundary are ordered by input index.

The experiment compares one simple heuristic with direct cosine, not every possible graph
method. The graph weight and thresholds are examples, not fitted parameters. The injected
corruption identifies changed indices, not necessarily incorrect semantics; two images may
have interchangeable captions. For claims about genuine errors, human-verified annotations
and an independent validation set are needed. Do not select parameters on the test split.

## NumPy reference (offline)

For development, a reference implementation builds the two same-modality exact k-NN
layers using NumPy; it does not call EdgeCase, infer cross-modal edges, or build caption
edges. Use it to validate scoring and run a synthetic smoke experiment with no model downloads:

```bash
python examples/multimodal_caption_benchmark.py --source synthetic --backend numpy --count 128 --seed 42
python examples/multimodal_caption_benchmark.py --source synthetic --backend numpy --count 128 --seed 7
python examples/multimodal_caption_benchmark.py --source synthetic --backend numpy --count 128 --seed 123
python -m unittest discover -s tests/python -p test_multimodal_benchmark.py -v
```

Observed results (NumPy 2.3.5, 128 generated pairs, 26 injected mismatches per run,
k=5, threshold=0.1, graph weight=0.25):

| Seed | Cosine AP | Graph-augmented AP | Cosine found / 26 | Graph found / 26 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.9791 | 0.9732 | 25 | 23 |
| 7 | 0.9805 | 0.9791 | 25 | 25 |
| 123 | 0.9811 | 0.9774 | 25 | 25 |

The added neighborhood feature did **not** improve ranking in these synthetic trials.
These results verify the experiment mechanics only. They are not measurements of the
EdgeCase Rust core, CLIP, or Flickr8k and they do not establish benefit on real datasets.
The Flickr8k + CLIP + EdgeCase run remains to be executed in an environment with network
access, model dependencies, and a compiled EdgeCase extension.

The reported construction time excludes embedding computation and SVG rendering; reference
and EdgeCase timings are not directly comparable because they construct different graphs.
