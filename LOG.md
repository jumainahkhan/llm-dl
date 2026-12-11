# Log

- Went with characters as tokens. Simple, and the vocab is only 65.
- Model is 12 layers, 768 dim, ~85M params. Probably too big for 1.1M chars.
- Mac was too slow: 2.6 s/step, over 2 hours for 3,000 steps. Moved to Colab L4: 0.43 s/step, done in 23 min.
- Val loss bottomed out at step 1,250, then it overfit. Using that checkpoint.
- Re-ran on Colab L4 (2 Dec) with outputs saved: best val again at step 1,250. Full log is in the notebook.
- Shortened the LR schedule to 1,500 steps (100 warmup, eval every 100) so the best checkpoint gets the low-LR end of the decay.
- Switched to an 80/10/10 split with a test set, and score validation on the whole split instead of random batches.
- Re-ran on Colab L4 (3 Dec): best val at step 1,000, 11 min. Test loss 1.73, the number to report.
- Test is much worse than val because test is a play the model never trained on; the old 1.50 val was partly flattering.
- Attention now uses PyTorch's fused scaled_dot_product_attention; same losses, and on a T4 a step is 11% faster for the big model and 24% for the small one. No difference on the Mac.
- Moved training into a train_model function so the big and small models train with exactly the same code, schedule and batch order.
- Ablation on a Colab T4 (11 Dec): big model (85M) test loss 1.76, small model (11M) test loss 1.76. The small one ties with 8x fewer parameters and half the overfitting gap, so the big model is more than this data needs.
- The small model's best checkpoint was its last step, so it was still improving; the big model's best moved to step 1,200 and scored a bit worse on test than the 3 Dec run, which shows how noisy picking by validation is.
- Trained the small model a second time with a 3,000-step schedule, since 1,500 was picked for the big model and cut the small one short.
- Re-ran everything on a Colab L4 (11 Dec): big test 1.74, small 1.74 at 1,500 steps, small 1.72 at 3,000 steps (best at step 2,600). With a schedule that suits it, the small model beats the big one on validation and test in 3.5 min against 9.
- Small model with a higher learning rate (Jumainah, Colab T4, 11 Dec): peak 1e-3 to 1e-4, 200 warmup, 2,500 steps. Best at step 1,400, test 1.73, so the same quality as 3e-4 in about half the steps. Notebook in experiments/small_model_lr1e-3.ipynb.
