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

**Colab:** upload the notebook, pick a GPU runtime, Run all.

**Locally:**

```bash
uv sync
uv run jupyter lab
```

To skip training and go straight to the interactive demo, set `TRAIN = False`. This loads `checkpoints/best.pt`.

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
