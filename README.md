# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level GPT trained on Tiny Shakespeare.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Results

The data is split 80/10/10 into train, validation and test, in order. The test set is mostly *The Taming of the Shrew*, a play the model never sees in training, so test loss is the number we report. The best checkpoint is the one with the lowest validation loss.

The main model is the size the brief was tested with: 85.25M parameters (12 layers, 8 heads, 768-dim), trained for 1,500 steps. To check whether it is too big for 1.1M characters (issue #4), we trained a small model (6 layers, 6 heads, 384-dim, 10.7M parameters) with everything else identical: same data, schedule, batch order and seed. The 1,500-step schedule was picked for the big model and the small one was still improving at its end, so we also trained the small model for 3,000 steps. All three runs were on a Colab L4 (11 Dec):

| | Big | Small | Small, 3,000 steps |
|---|---|---|---|
| Parameters | 85.3M | 10.7M | 10.7M |
| Best step | 1,000 | 1,499 (last) | 2,600 |
| Train loss | 1.098 | 1.288 | 1.076 |
| Validation loss | 1.430 | 1.479 | 1.405 |
| **Test loss** | **1.736** | **1.740** | **1.715** |
| Test perplexity | 5.67 | 5.70 | 5.56 |
| Train-validation gap | 0.332 | 0.191 | 0.329 |
| Training time | 9.0 min | 1.8 min | 3.5 min |

With the same schedule, the small model ties the big one on test with 8x fewer parameters and a fifth of the training time. The big model spends its extra capacity memorising the training plays, which helps on validation (the end of a play it trained on) but not on the unseen test play. Given a schedule that suits it, the small model beats the big one on validation and test in less than half the time. The 12-layer model is larger than this data needs; we keep it as the main model because it is the configuration the brief asks for.

Sample from the big model (notebook's Generation cell, temperature 0.8, seed 42):

```
O God, O God!

GLOUCESTER:
Prant gone, my daughter, and young Romeo,
Against the prince.

CAMILLO:
Alas, I will be changed for the world
```

## Run

Use a GPU runtime. An L4 or A100 is expected; the timings above are from an L4, and a free T4 takes about twice as long. Attention uses PyTorch's fused `scaled_dot_product_attention`, which on a T4 makes a step about 11% faster for the big model and 24% for the small one, with less memory.

**Colab:** upload the notebook, pick a GPU runtime, Run all. With no checkpoints present, it trains the big model (about 9 min on an L4, 18 min on a T4) and then the two small models for the ablation (about 5 min on an L4). Set `RUN_ABLATION = False` in the ablation cell to skip them.

**Locally:**

```bash
uv sync
uv run jupyter lab
```

Checkpoints are not in git. The notebook looks for `checkpoints/best.pt` (and `checkpoints/small.pt` and `checkpoints/small_3000.pt` for the ablation) and retrains whenever one is missing or was made with a different data split. The old [`v1-checkpoint` release](https://github.com/jumainahkhan/llm-dl/releases/tag/v1-checkpoint) holds a model trained on the earlier 90/10 split, so the notebook retrains even when it downloads it; set `DOWNLOAD_CKPT = False` to skip the download.

Set `TRAIN = True` in the Training cell to force a retrain. Each run saves to its own `checkpoints/run_<name>_<time>.pt` and `runs/train_log_<name>_<time>.txt`, and replaces `checkpoints/best.pt` only when it finishes.

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
