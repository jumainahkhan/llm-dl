# llm-dl

Miniproject 2 for Deep Learning (14x050, UNIGE): a character-level, GPT-style transformer trained on Tiny Shakespeare that generates Shakespeare-like text from a seed string.

**Authors:** Saifudeen Hisham Kolikara Mahin & Jumainah Khan

## Setup

```bash
uv sync
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/input.txt --create-dirs
uv run jupyter lab
```

Or open the notebook in [Google Colab](https://colab.research.google.com/) to use a GPU.

## Files

- `miniproject2_language_model.ipynb`: assignment brief, with our solution below it
- `data/`: dataset (not committed)
