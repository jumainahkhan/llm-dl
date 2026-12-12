# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level GPT trained on Tiny Shakespeare.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Results

The data is split 80/10/10 into train, validation and test, in order. The test set is mostly *The Taming of the Shrew*, a play the model never sees in training, so test loss is the number we report. The best checkpoint is the one with the lowest validation loss.

The main model is the size the brief was tested with: 85.25M parameters (12 layers, 8 heads, 768-dim), trained for 1,500 steps. Issue #4 asked whether that is too big for 1.1M characters, so the notebook also runs:

- **an ablation:** a small model (6 layers, 6 heads, 384-dim, 10.7M parameters) with everything else identical, plus the same small model trained for 3,000 steps, since 1,500 steps were picked for the big model;
- **three seeds** of each of those three models, to measure run-to-run noise;
- **a scaling experiment:** five sizes from 0.4M to 85M parameters, each on 25%, 50% and 100% of the training text;
- **ensembles** that average the predictions of the trained models;
- **distillation:** a small model trained to copy the six-model ensemble's predictions.

All of it ran on a Colab T4 on 11 Dec, except distillation (L4, 12 Dec). Test loss, mean ± standard deviation over three seeds:

| | Parameters | Validation loss | **Test loss** |
|---|---|---|---|
| Big, 1,500 steps | 85.3M | 1.428 ± 0.003 | **1.741 ± 0.010** |
| Small, 1,500 steps | 10.7M | 1.484 ± 0.005 | **1.750 ± 0.013** |
| Small, 3,000 steps | 10.7M | 1.407 ± 0.005 | **1.722 ± 0.015** |
| Small, 3,000 steps, distilled from the ensemble | 10.7M | 1.377 ± 0.001 | **1.678 ± 0.007** |
| Ensemble: the 3 big + the 3 small 3,000-step models | 288M | 1.340 | **1.604** |

What we found:

- **Size alone makes no difference.** With the same schedule, the small model is within noise of the big one (0.009 ± 0.010 apart on test) with an eighth of the parameters and a sixth of the time per step. The big model's extra capacity goes into memorising: it is better on training text and on validation (the end of a play it trained on), but not on the unseen test play.
- **A small model trained a bit longer is probably better.** With 3,000 steps the small model is 0.020 ± 0.011 lower on test (1.9 standard errors) and clearly lower on validation, in about a third of the big model's training time.
- **The big model is several times larger than the data can use.** In the scaling experiment, every size from 3M to 25M parameters is within 0.02 of the others on the full data, the big model is a little worse, and with less data the best size shrinks to 3M. Halving the data costs about 0.2 in test loss; picking the best size gains only 0.03 to 0.06.
- **Ensembling helps most.** Averaging three seeds lowers test loss by 0.07 to 0.10, three small models (32M parameters in all) match three big ones, and all six together reach 1.604 (perplexity 4.97, against 5.71 for the big model alone).
- **Distillation gives the best single model.** A small model trained on the ensemble's predicted probabilities (half weight) and the true characters (half weight) reaches 1.678, 0.044 ± 0.010 better than the plain small model and 0.064 better than the big one. It recovers about a third of the ensemble's gain at the cost of one small model. Training it for 6,000 steps instead of 3,000 lowers validation loss but not test loss beyond noise (0.013 ± 0.014), so 3,000 steps is enough.

We keep the 12-layer model as the main model because it is the configuration the brief asks for. Sample from it (notebook's Generation cell, temperature 0.8, seed 42):

```
O God, O God!

GLOUCESTER:
Pray you, marry, that I know you.

GLOUCESTER:
And that will not I.

LADY ANNE:
Tut, I will, dever; and I come, you'll stand at.
```

## Run

Use a GPU runtime. An L4 or A100 is expected; the numbers above come from a T4, which takes about twice as long. Attention uses PyTorch's fused `scaled_dot_product_attention`, which on a T4 makes a step about 11% faster for the big model and 24% for the small one, with less memory.

**Colab:** upload the notebook, pick a GPU runtime, Run all. With nothing saved yet, it trains:

- the big model: about 20 min on a T4, 9 on an L4;
- the two small models for the ablation: about 11 min on a T4;
- the seeds, scaling, ensemble and distillation sections: about 3.5 hours on a T4. Set `RUN_EXPERIMENTS = False` to skip them, or `RUN_ABLATION = False` to skip the ablation too.

On Colab the notebook mounts Google Drive and keeps `checkpoints/` and `runs/` in a Drive folder `llm-dl`, so if the runtime disconnects, Run all again continues where it stopped. Set `SAVE_TO_DRIVE = False` in the Setup cell to keep everything on the runtime instead.

**Locally:**

```bash
uv sync
uv run jupyter lab
```

Checkpoints are not in git. Every training cell skips a run whose checkpoint already exists (and was made with the current data split and settings), and trains it otherwise. The seeds, scaling and ensemble sections record their scores in `runs/experiments.json`. The old [`v1-checkpoint` release](https://github.com/jumainahkhan/llm-dl/releases/tag/v1-checkpoint) holds a model trained on the earlier 90/10 split, so the notebook retrains even when it downloads it; set `DOWNLOAD_CKPT = False` to skip the download.

Set `TRAIN = True` in the Training cell to force the big model to retrain. Each run writes its own log to `runs/train_log_<name>_<time>.txt` and replaces `checkpoints/best.pt` only when it finishes.

## Files

- `miniproject2_language_model.ipynb`: assignment brief and solution
- `dataset/input.txt`: Tiny Shakespeare
