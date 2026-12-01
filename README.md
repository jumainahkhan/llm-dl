# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level GPT trained on Tiny Shakespeare.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Results

85.25M parameters (12 layers, 8 heads, 768-dim), 3,000 steps on a Colab L4 (23 min). Best checkpoint at step 1,250, after which it overfits.

| Split | Cross-entropy | Perplexity |
|---|---|---|
| Train | 1.067 | 2.91 |
| Validation | 1.502 | 4.49 |

```
O God, O God!

GLOUCESTER:
Pray you, let me have seen your grace.
```

## Run

**Colab:** upload the notebook, pick a GPU runtime (L4 or better), Run all. The checkpoint is not in the repo, so a fresh runtime trains from scratch (about 23 min on an L4).

**Locally:**

```bash
uv sync
uv run jupyter lab
```

If `checkpoints/best.pt` exists, the notebook skips training and loads it, going straight to evaluation and the interactive demo. Set `TRAIN = True` in the Training cell to retrain (this overwrites the checkpoint).

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
