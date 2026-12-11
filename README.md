# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level GPT trained on Tiny Shakespeare.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Results

The data is split 80/10/10 into train, validation and test, in order. The test set is mostly *The Taming of the Shrew*, a play the model never sees in training, so test loss is the number we report. The best checkpoint is the one with the lowest validation loss.

The main model is the size the brief was tested with: 85.25M parameters (12 layers, 8 heads, 768-dim), trained for 1,500 steps. To check whether it is too big for 1.1M characters (issue #4), we trained a small model (6 layers, 6 heads, 384-dim, 10.7M parameters) with everything else identical: same data, schedule, batch order and seed. Both runs were on a Colab T4 (11 Dec):

| | Big (85.3M) | Small (10.7M) |
|---|---|---|
| Best step | 1,200 | 1,499 (last) |
| Train loss | 1.016 | 1.288 |
| Validation loss | 1.432 | 1.483 |
| **Test loss** | **1.764** | **1.757** |
| Test perplexity | 5.83 | 5.79 |
| Train-validation gap | 0.416 | 0.194 |
| Time per step | 0.64 s | 0.12 s |
| Training time | 18 min | 3 min |

The small model matches the big one on test with 8x fewer parameters, half the overfitting gap and a fifth of the training time, and it was still improving when the schedule ended. The big model spends its extra capacity memorising the training plays, which helps on validation (the end of a play it trained on) but not on the unseen test play. The 12-layer model is larger than this data needs; we keep it as the main model because it is the configuration the brief asks for.

Sample from the big model (notebook's Generation cell, temperature 0.8, seed 42):

```
O God, O God!

GEORCESTER:
Plantagenet, my lord.

KING RICHARD III:
The accuse is fair comfort, or the state king,
Who, being Richard man, my good lord, and awry.
```

## Run

Use a GPU runtime. The timings above are from a T4; an L4 or A100 is expected and faster (the big model took 11 min on an L4). Attention uses PyTorch's fused `scaled_dot_product_attention`, which on a T4 makes a step about 11% faster for the big model and 24% for the small one, with less memory.

**Colab:** upload the notebook, pick a GPU runtime, Run all. With no checkpoint present, it trains the big model (about 18 min on a T4, 11 min on an L4) and then the small one for the ablation (about 3 min on a T4). Set `RUN_ABLATION = False` in the ablation cell to skip the small model.

**Locally:**

```bash
uv sync
uv run jupyter lab
```

Checkpoints are not in git. The notebook looks for `checkpoints/best.pt` (and `checkpoints/small.pt` for the ablation) and retrains whenever one is missing or was made with a different data split. The old [`v1-checkpoint` release](https://github.com/jumainahkhan/llm-dl/releases/tag/v1-checkpoint) holds a model trained on the earlier 90/10 split, so the notebook retrains even when it downloads it; set `DOWNLOAD_CKPT = False` to skip the download.

Set `TRAIN = True` in the Training cell to force a retrain. Each run saves to its own `checkpoints/run_<name>_<time>.pt` and `runs/train_log_<name>_<time>.txt`, and replaces `checkpoints/best.pt` only when it finishes.

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
