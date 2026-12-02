# Log

- Went with characters as tokens. Simple, and the vocab is only 65.
- Model is 12 layers, 768 dim, ~85M params. Probably too big for 1.1M chars.
- Mac was too slow: 2.6 s/step, over 2 hours for 3,000 steps. Moved to Colab L4: 0.43 s/step, done in 23 min.
- Val loss bottomed out at step 1,250, then it overfit. Using that checkpoint.
- Re-ran on Colab L4 (2 Dec) with outputs saved: best val again at step 1,250. Full log is in the notebook.