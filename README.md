# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level GPT trained on Tiny Shakespeare.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Results

85.25M parameters (12 layers, 8 heads, 768-dim), 3,000 steps on a Colab L4 (24 min). Best checkpoint at step 1,250, after which it overfits; the full training log is in the notebook.

| Split | Cross-entropy | Perplexity |
|---|---|---|
| Train | 1.069 | 2.91 |
| Validation | 1.501 | 4.49 |

Sample from the notebook's Generation cell (temperature 0.8, seed 42):

```
O God, O God!

GLOUCESTER:
Poor grace and distant love! what, whence may be bound,
will not be roughed with us. I will see with thee
To be more than this place to understand
The marriage of heaven, their war.
```

## Run

The trained weights (341 MB) are not in git. They are attached to the [`v1-checkpoint` release](https://github.com/jumainahkhan/llm-dl/releases/tag/v1-checkpoint), and the notebook downloads them automatically when `checkpoints/best.pt` is missing, then skips training. The repo is private, so the download needs a GitHub login; without one, the notebook trains from scratch instead (about 24 min on an L4).

**Colab:** upload the notebook, pick a GPU runtime (L4 or better), Run all. To use the release instead of training, first add a GitHub token as a secret named `GITHUB_TOKEN` (key icon in the left sidebar) and give the notebook access.

**Locally:**

```bash
uv sync
uv run jupyter lab
```

If you're logged in with `gh`, the notebook downloads the checkpoint on its own. To fetch it by hand:

```bash
gh release download v1-checkpoint -R jumainahkhan/llm-dl -p best.pt -D checkpoints
```

Set `TRAIN = True` in the Training cell to retrain (each run saves to its own `checkpoints/run_<time>.pt` and `runs/train_log_<time>.txt`, and replaces `checkpoints/best.pt` only when it finishes), or `DOWNLOAD_CKPT = False` to always train from scratch.

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
