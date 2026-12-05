# How Stable Are Unsupervised Topics?

**Embedding choice vs. clustering algorithm on arXiv abstracts**
CS 472 final project, Tanmay Ghate and Aryan Sharma (NAU, Fall 2026)

We cluster arXiv abstracts with 4 embeddings and 4 clustering algorithms, rerun
each with 10 seeds, and measure how much the topics change (ARI) and how well
they match the arXiv categories (NMI).

Results and figures: https://tg769.github.io/topic-stability/

## Requirements

- Python 3.11 or newer
- About 8 GB of RAM for the 20,000 abstract run
- Internet for step 1 (downloads the data and the embedding models)
- A GPU is optional. Embeddings use CUDA or Apple MPS if available, otherwise CPU.

## Setup

```bash
git clone https://github.com/tg769/topic-stability
cd topic-stability
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml` then `conda activate topic-stability`.

## Run it

```bash
python scripts/prepare_data.py --n 20000     # 1. sample abstracts and embed them
python scripts/run_experiments.py --n 20000  # 2. all clustering runs
python scripts/analyze.py --n 20000          # 3. result tables
python scripts/make_figures.py --n 20000     # 4. figures
```

- Step 1 took about 40 minutes on a MacBook Air M4. Step 2 is the slowest step. It uses all CPU cores; add `--jobs 1` if you run out of memory.
- For a quick test, use `--n 5000` in every step.
- To check the scoring code: `python -m pytest tests`

## Data

- Source: [`gfissore/arxiv-abstracts-2021`](https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021) on Hugging Face. Step 1 downloads it, nothing to get by hand.
- `data/ids_n20000.csv`: the exact papers we sampled (arXiv id and category).
- `data/sample_n20000.csv` and `embeddings/`: made by step 1 (not in the repo because of size).

## Output

- `results/n20000/`: CSV tables (`summary.csv` has the main numbers)
- `figures/`: all figures

All settings and seeds (0 to 9) are in `config.yaml`, so reruns with the same package versions give the same numbers.

## Folders

```
config.yaml    settings and seeds
data/          sampled paper ids and data notes
topicstab/     shared code (data, embeddings, clustering, metrics)
scripts/       one script per step
results/       our result tables
figures/       our figures
tests/         tests for the scoring code
docs/          project website
```

## License

MIT, see [LICENSE](LICENSE). The arXiv data copy (`gfissore/arxiv-abstracts-2021`) is CC0.
