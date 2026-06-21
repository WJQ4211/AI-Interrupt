# AI-Interrupt

Cross-layer trajectory SAE experiment framework for LLM interpretability.

## What it does

- Loads a public text corpus, with a small local fallback if the dataset is unavailable.
- Extracts hidden states from a HuggingFace causal language model when available.
- Falls back to a tiny local Transformer so the pipeline can still be smoke-tested offline.
- Trains two baselines:
  - a single-layer sparse autoencoder
  - a cross-layer trajectory sparse autoencoder with a continuity regularizer

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python experiment_framework.py
```

## Notes

- Default model: `sshleifer/tiny-gpt2`.
- Default dataset: `wikitext` / `wikitext-2-raw-v1`.
- On Windows, Hugging Face may warn about symlink caching. That warning is safe for smoke tests.
- If the pretrained model or dataset cannot be downloaded, the code automatically falls back to a local tiny transformer and fallback texts.

## Suggested next experiments

1. Increase `max_samples` and `max_steps` for a longer training run.
2. Change `layer_indices` and `window_size` to test different cross-layer spans.
3. Replace the fallback model with a larger local checkpoint once resources allow.
