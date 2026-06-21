"""Cross-layer trajectory SAE experiment framework.

This module is intentionally written as a self-contained baseline that can be
copied into a notebook or imported as a script. It implements:

* a generic HuggingFace-compatible transformer adapter for hidden-state hooks
* a text dataset loader with a small fallback corpus
* a single-layer SAE baseline
* a cross-layer trajectory SAE with a continuity regularizer
* a trainer and a smoke-test entry point

Dependencies:
* torch
* transformers
* datasets (optional, with fallback text if unavailable)

If a specific model cannot be downloaded locally, switch `model_name` to a
cached checkpoint or a tiny local model.
"""

from __future__ import annotations

import re
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from datasets import load_dataset
except Exception:  # pragma: no cover - optional dependency
    load_dataset = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as exc:  # pragma: no cover - hard dependency for LLM mode
    AutoModelForCausalLM = None
    AutoTokenizer = None
    _TRANSFORMERS_IMPORT_ERROR = exc
else:
    _TRANSFORMERS_IMPORT_ERROR = None


FALLBACK_TEXTS: List[str] = [
    "The model learns representations across layers.",
    "Interpretability benefits from structured probes and sparse codes.",
    "Cross-layer continuity may reveal how concepts evolve.",
    "A small smoke test helps validate tensor shapes before scale-up.",
    "Sparse autoencoders can be trained on hidden activations.",
]


@dataclass
class ExperimentConfig:
    model_name: str = "sshleifer/tiny-gpt2"
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    text_field: str = "text"
    max_samples: int = 64
    batch_size: int = 4
    seq_len: int = 64
    layer_indices: Tuple[int, ...] = (0, 1)
    window_size: int = 2
    window_stride: int = 1
    hidden_dim: int = 128
    latent_dim: int = 32
    learning_rate: float = 1e-3
    sparsity_weight: float = 1e-3
    continuity_weight: float = 1e-2
    max_steps: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    use_fallback_texts: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextCorpus:
    """Loads a public text corpus or falls back to a small local sample."""

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def load_texts(self) -> List[str]:
        if load_dataset is None:
            if not self.config.use_fallback_texts:
                raise RuntimeError(
                    "datasets is unavailable and fallback texts are disabled."
                )
            return FALLBACK_TEXTS[: self.config.max_samples]

        try:
            dataset = load_dataset(
                self.config.dataset_name,
                self.config.dataset_config,
                split="train",
            )
            texts: List[str] = []
            for item in dataset:
                text = str(item.get(self.config.text_field, "")).strip()
                if text:
                    texts.append(text)
                if len(texts) >= self.config.max_samples:
                    break
            if texts:
                return texts
        except Exception:
            if not self.config.use_fallback_texts:
                raise

        return FALLBACK_TEXTS[: self.config.max_samples]


class TokenBatcher:
    """Tokenizes texts and packs them into fixed-length batches."""

    def __init__(self, tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.seq_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
        assert input_ids.ndim == 2, f"expected [B, T], got {tuple(input_ids.shape)}"
        if attention_mask is not None:
            assert attention_mask.shape == input_ids.shape
        return input_ids


class MiniTokenizer:
    """A tiny word-level tokenizer used by the offline fallback transformer."""

    def __init__(self, texts: Sequence[str], max_vocab_size: int = 5000):
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(self._tokenize(text))

        self.pad_token_id = 0
        self.unk_token_id = 1
        self.token_to_id: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        for token, _ in counter.most_common(max_vocab_size - 2):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def encode_batch(
        self, texts: Sequence[str], seq_len: int, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        input_ids = torch.full((len(texts), seq_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
        for row_index, text in enumerate(texts):
            token_ids = [
                self.token_to_id.get(token, self.unk_token_id)
                for token in self._tokenize(text)
            ][:seq_len]
            if token_ids:
                input_ids[row_index, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
                attention_mask[row_index, : len(token_ids)] = 1
        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
        }


class TinyTransformerAdapter(nn.Module):
    """A small local transformer for offline smoke tests.

    This is not a language model checkpoint. It exists so the framework can be
    executed without downloading external weights.
    """

    def __init__(
        self,
        texts: Sequence[str],
        device: str,
        hidden_size: int,
        num_layers: int = 4,
        num_heads: int = 4,
        max_positions: int = 512,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.tokenizer = MiniTokenizer(list(texts) + FALLBACK_TEXTS)
        self.hidden_size_value = hidden_size
        if hidden_size % num_heads != 0:
            num_heads = 1
        self.token_embedding = nn.Embedding(len(self.tokenizer.token_to_id), hidden_size)
        self.position_embedding = nn.Embedding(max_positions, hidden_size)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=hidden_size * 4,
                    batch_first=True,
                    activation="gelu",
                )
                for _ in range(num_layers)
            ]
        )
        self.to(self.device)
        self.eval()

    @property
    def hidden_size(self) -> int:
        return self.hidden_size_value

    def tokenize(self, texts: Sequence[str], seq_len: int) -> Dict[str, torch.Tensor]:
        return self.tokenizer.encode_batch(texts, seq_len, self.device)

    @torch.no_grad()
    def collect_hidden_states(
        self,
        texts: Sequence[str],
        seq_len: int,
        layer_indices: Sequence[int],
    ) -> Dict[int, torch.Tensor]:
        batch = self.tokenize(texts, seq_len)
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"].bool()
        batch_size, token_count = input_ids.shape
        position_ids = torch.arange(token_count, device=self.device).unsqueeze(0).expand(batch_size, -1)
        x = self.token_embedding(input_ids) + self.position_embedding(position_ids)
        x = x * attention_mask.unsqueeze(-1)

        hidden_states: List[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=~attention_mask)
            hidden_states.append(x)

        collected: Dict[int, torch.Tensor] = {}
        for layer_idx in layer_indices:
            if layer_idx < 0 or layer_idx >= len(hidden_states):
                raise ValueError(
                    f"layer_idx={layer_idx} is out of range for a {len(hidden_states)}-layer fallback model"
                )
            state = hidden_states[layer_idx]
            assert state.ndim == 3, f"expected [B, T, D], got {tuple(state.shape)}"
            collected[layer_idx] = state.detach().cpu()
        return collected


class HuggingFaceTransformerAdapter:
    """Wraps a causal LM and exposes layer hidden states for SAE training."""

    def __init__(self, model_name: str, device: str):
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError(
                "transformers is required for the HuggingFace adapter."
            ) from _TRANSFORMERS_IMPORT_ERROR

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.layer_modules = self._resolve_layer_modules()

    def _resolve_layer_modules(self) -> nn.ModuleList:
        # Common stable HuggingFace layouts. If the model family changes, extend here.
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return self.model.gpt_neox.layers
        raise ValueError("Unsupported transformer architecture for hidden-state hooks.")

    @property
    def hidden_size(self) -> int:
        if hasattr(self.model.config, "hidden_size"):
            return int(self.model.config.hidden_size)
        if hasattr(self.model.config, "n_embd"):
            return int(self.model.config.n_embd)
        raise ValueError("Cannot infer hidden size from model config.")

    def tokenize(self, texts: Sequence[str], seq_len: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    @torch.no_grad()
    def collect_hidden_states(
        self,
        texts: Sequence[str],
        seq_len: int,
        layer_indices: Sequence[int],
    ) -> Dict[int, torch.Tensor]:
        batch = self.tokenize(texts, seq_len)
        outputs = self.model(
            **batch,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Model did not return hidden states.")

        collected: Dict[int, torch.Tensor] = {}
        for layer_idx in layer_indices:
            state = hidden_states[layer_idx + 1]  # index 0 is embeddings
            assert state.ndim == 3, f"expected [B, T, D], got {tuple(state.shape)}"
            collected[layer_idx] = state.detach().cpu()
        return collected


class ActivationWindowBuilder:
    """Builds cross-layer windows from per-layer hidden states."""

    def __init__(self, window_size: int, stride: int):
        self.window_size = window_size
        self.stride = stride

    def build(
        self,
        hidden_states: Dict[int, torch.Tensor],
        layer_order: Sequence[int],
    ) -> torch.Tensor:
        ordered = [hidden_states[idx] for idx in layer_order]
        assert ordered, "layer_order must not be empty"
        batch_size, seq_len, hidden_dim = ordered[0].shape
        for tensor in ordered:
            assert tensor.shape == (batch_size, seq_len, hidden_dim)

        if self.window_size > len(ordered):
            raise ValueError("window_size cannot exceed the number of selected layers.")

        windows: List[torch.Tensor] = []
        for start in range(0, len(ordered) - self.window_size + 1, self.stride):
            window = torch.stack(ordered[start : start + self.window_size], dim=1)
            # [B, W, T, D]
            assert window.ndim == 4
            windows.append(window)

        if not windows:
            raise RuntimeError("No layer windows were generated.")

        result = torch.cat(windows, dim=0)
        # [B * num_windows, W, T, D]
        assert result.ndim == 4, f"expected 4D window tensor, got {tuple(result.shape)}"
        return result


class SingleLayerSAE(nn.Module):
    """Baseline sparse autoencoder over a single hidden-state vector."""

    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        assert x.ndim == 2, f"expected [N, D], got {tuple(x.shape)}"
        latent = F.relu(self.encoder(x))
        recon = self.decoder(latent)
        assert recon.shape == x.shape
        return {"latent": latent, "recon": recon}


class CrossLayerTrajectorySAE(nn.Module):
    """Shared encoder/decoder across a layer trajectory window.

    Input shape: [N, W, D]
    Output shape:
        latent: [N, W, K]
        recon:  [N, W, D]
    """

    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        assert x.ndim == 3, f"expected [N, W, D], got {tuple(x.shape)}"
        n, window_size, hidden_dim = x.shape
        flat = x.reshape(n * window_size, hidden_dim)
        latent_flat = F.relu(self.encoder(flat))
        recon_flat = self.decoder(latent_flat)
        latent = latent_flat.reshape(n, window_size, -1)
        recon = recon_flat.reshape(n, window_size, hidden_dim)
        assert recon.shape == x.shape
        return {"latent": latent, "recon": recon}


@dataclass
class LossWeights:
    reconstruction: float = 1.0
    sparsity: float = 1e-3
    continuity: float = 1e-2


class SAELossComputer:
    def __init__(self, weights: LossWeights):
        self.weights = weights

    def single_layer_loss(
        self, x: torch.Tensor, outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        recon = outputs["recon"]
        latent = outputs["latent"]
        recon_loss = F.mse_loss(recon, x)
        sparsity_loss = latent.abs().mean()
        total = (
            self.weights.reconstruction * recon_loss
            + self.weights.sparsity * sparsity_loss
        )
        return {
            "total": total,
            "reconstruction": recon_loss.detach(),
            "sparsity": sparsity_loss.detach(),
        }

    def trajectory_loss(
        self, x: torch.Tensor, outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        recon = outputs["recon"]
        latent = outputs["latent"]
        recon_loss = F.mse_loss(recon, x)
        sparsity_loss = latent.abs().mean()
        if latent.size(1) > 1:
            continuity_loss = F.mse_loss(latent[:, 1:, :], latent[:, :-1, :])
        else:
            continuity_loss = torch.zeros((), device=x.device)
        total = (
            self.weights.reconstruction * recon_loss
            + self.weights.sparsity * sparsity_loss
            + self.weights.continuity * continuity_loss
        )
        return {
            "total": total,
            "reconstruction": recon_loss.detach(),
            "sparsity": sparsity_loss.detach(),
            "continuity": continuity_loss.detach(),
        }


class Trainer:
    """Trains SAE modules on hidden activations extracted from a transformer."""

    def __init__(
        self,
        config: ExperimentConfig,
        adapter: HuggingFaceTransformerAdapter,
        loss_weights: LossWeights,
    ):
        self.config = config
        self.adapter = adapter
        self.losses = SAELossComputer(loss_weights)

    def _sample_text_batches(self, texts: Sequence[str]) -> Iterator[List[str]]:
        batch_size = self.config.batch_size
        for start in range(0, len(texts), batch_size):
            yield list(texts[start : start + batch_size])

    def train_single_layer(
        self,
        model: SingleLayerSAE,
        texts: Sequence[str],
    ) -> Dict[str, float]:
        model.train()
        model.to(self.config.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)

        totals: Dict[str, float] = {"total": 0.0, "reconstruction": 0.0, "sparsity": 0.0}
        steps = 0
        for batch_texts in self._sample_text_batches(texts):
            hidden_states = self.adapter.collect_hidden_states(
                batch_texts, self.config.seq_len, self.config.layer_indices
            )
            layer_idx = self.config.layer_indices[0]
            token_states = hidden_states[layer_idx].to(self.config.device)
            # [B, T, D] -> [B*T, D]
            batch, seq_len, hidden_dim = token_states.shape
            assert hidden_dim == model.encoder.in_features
            flat = token_states.reshape(batch * seq_len, hidden_dim)
            outputs = model(flat)
            loss_dict = self.losses.single_layer_loss(flat, outputs)

            optimizer.zero_grad(set_to_none=True)
            loss_dict["total"].backward()
            optimizer.step()

            for key in totals:
                totals[key] += float(loss_dict[key].detach())
            steps += 1
            if steps >= self.config.max_steps:
                break

        return {key: value / max(steps, 1) for key, value in totals.items()}

    def train_trajectory(
        self,
        model: CrossLayerTrajectorySAE,
        texts: Sequence[str],
    ) -> Dict[str, float]:
        model.train()
        model.to(self.config.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)

        totals: Dict[str, float] = {
            "total": 0.0,
            "reconstruction": 0.0,
            "sparsity": 0.0,
            "continuity": 0.0,
        }
        builder = ActivationWindowBuilder(self.config.window_size, self.config.window_stride)
        steps = 0
        for batch_texts in self._sample_text_batches(texts):
            hidden_states = self.adapter.collect_hidden_states(
                batch_texts, self.config.seq_len, self.config.layer_indices
            )
            windows = builder.build(hidden_states, self.config.layer_indices)
            # windows: [B * num_windows, W, T, D]
            # For the current baseline, train on token-level averaged trajectories.
            window_mean = windows.mean(dim=2).to(self.config.device)
            assert window_mean.ndim == 3, f"expected [N, W, D], got {tuple(window_mean.shape)}"
            assert window_mean.size(2) == model.encoder.in_features
            outputs = model(window_mean)
            loss_dict = self.losses.trajectory_loss(window_mean, outputs)

            optimizer.zero_grad(set_to_none=True)
            loss_dict["total"].backward()
            optimizer.step()

            for key in totals:
                totals[key] += float(loss_dict[key].detach())
            steps += 1
            if steps >= self.config.max_steps:
                break

        return {key: value / max(steps, 1) for key, value in totals.items()}


def build_framework(config: Optional[ExperimentConfig] = None):
    config = config or ExperimentConfig()
    set_seed(config.seed)
    corpus = TextCorpus(config)
    texts = corpus.load_texts()
    try:
        adapter = HuggingFaceTransformerAdapter(config.model_name, config.device)
        print(f"Using HuggingFace model: {config.model_name}")
    except Exception as exc:
        print(f"Falling back to TinyTransformerAdapter because the pretrained model is unavailable: {exc}")
        adapter = TinyTransformerAdapter(
            texts=texts,
            device=config.device,
            hidden_size=config.hidden_dim,
            num_layers=max(config.layer_indices) + 1,
        )
    return config, texts, adapter


def smoke_test() -> None:
    config, texts, adapter = build_framework()
    batch_texts = texts[: config.batch_size]
    hidden_states = adapter.collect_hidden_states(
        batch_texts, config.seq_len, config.layer_indices
    )
    first_layer = hidden_states[config.layer_indices[0]]
    assert first_layer.ndim == 3
    hidden_dim = first_layer.size(-1)

    single_layer_model = SingleLayerSAE(hidden_dim, config.latent_dim)
    trajectory_model = CrossLayerTrajectorySAE(hidden_dim, config.latent_dim)

    trainer = Trainer(
        config=config,
        adapter=adapter,
        loss_weights=LossWeights(
            reconstruction=1.0,
            sparsity=config.sparsity_weight,
            continuity=config.continuity_weight,
        ),
    )

    single_metrics = trainer.train_single_layer(single_layer_model, texts)
    trajectory_metrics = trainer.train_trajectory(trajectory_model, texts)

    print("Single-layer SAE metrics:", single_metrics)
    print("Trajectory SAE metrics:", trajectory_metrics)
    print("Smoke test complete.")


if __name__ == "__main__":
    smoke_test()