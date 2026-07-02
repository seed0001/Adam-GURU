"""
Lineage training pipeline: custom transformer trained from scratch by the parent LLM.
- Parent (Ollama) writes training data in his voice → lineage_training_data.txt
- Small decoder-only transformer (nano-GPT style) trains on that text.
- Used when autonomous "train successor" runs (idle) or on demand.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

# Default paths under state_dir
LINEAGE_TRAINING_DATA = "lineage_training_data.txt"
LINEAGE_CHILD_CHECKPOINT = "lineage_child.pt"
LINEAGE_VOCAB = "lineage_vocab.json"

# Tiny transformer: a few layers, small dim, trained from scratch
DEFAULT_D_MODEL = 128
DEFAULT_N_LAYERS = 3
DEFAULT_N_HEADS = 4
DEFAULT_D_FF = 256
DEFAULT_MAX_LEN = 256
DEFAULT_VOCAB_SIZE = 256  # character-level, first 256 code points


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_len = max_len
        self.w_qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.w_qkv(x).view(B, T, 3, self.n_heads, self.d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class LineageTransformer(nn.Module):
    """Small decoder-only transformer (causal LM) trained from scratch on parent's text."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int = DEFAULT_MAX_LEN,
        d_model: int = DEFAULT_D_MODEL,
        n_layers: int = DEFAULT_N_LAYERS,
        n_heads: int = DEFAULT_N_HEADS,
        d_ff: int = DEFAULT_D_FF,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, max_len) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.embed(idx) + self.pos_embed[:, :T, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


def _build_vocab(text: str, max_size: int = DEFAULT_VOCAB_SIZE) -> dict[str, int]:
    """Character-level vocab: most common chars first, then rest by ord."""
    from collections import Counter
    ctr = Counter(text)
    common = [c for c, _ in ctr.most_common(max_size - 3)]
    vocab = {"<pad>": 0, "<unk>": 1, "\n": 2}
    for i, c in enumerate(common, start=3):
        if i >= max_size:
            break
        vocab[c] = len(vocab)
    while len(vocab) < max_size:
        for i in range(256):
            c = chr(i)
            if c not in vocab:
                vocab[c] = len(vocab)
                if len(vocab) >= max_size:
                    break
        if len(vocab) >= max_size:
            break
    return vocab


def _encode(text: str, vocab: dict[str, int]) -> list[int]:
    unk = vocab.get("<unk>", 1)
    return [vocab.get(c, unk) for c in text]


def _decode(ids: list[int], rev_vocab: dict[int, str]) -> str:
    unk = rev_vocab.get(1, "?")
    return "".join(rev_vocab.get(i, unk) for i in ids)


def _load_training_data(data_path: Path) -> str:
    if not data_path.exists():
        return ""
    return data_path.read_text(encoding="utf-8", errors="replace")


def _save_vocab(vocab: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, indent=0), encoding="utf-8")


def _load_vocab(path: Path) -> Optional[dict[str, int]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def train(
    state_dir: Path,
    steps: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    max_len: int = DEFAULT_MAX_LEN,
    device: Optional[str] = None,
) -> tuple[float, int]:
    """
    Train the child transformer on lineage_training_data.txt.
    Returns (final_loss, steps_run). Creates or loads checkpoint and vocab.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dir = Path(state_dir)
    data_path = state_dir / LINEAGE_TRAINING_DATA
    vocab_path = state_dir / LINEAGE_VOCAB
    ckpt_path = state_dir / LINEAGE_CHILD_CHECKPOINT

    text = _load_training_data(data_path)
    text = text.replace("\r\n", "\n").strip()
    if len(text) < 200:
        return 0.0, 0  # not enough data

    vocab = _load_vocab(vocab_path)
    if vocab is None:
        vocab = _build_vocab(text)
        _save_vocab(vocab, vocab_path)
    vocab_size = len(vocab)
    ids = _encode(text, vocab)
    if len(ids) < max_len + 1:
        return 0.0, 0

    model = LineageTransformer(
        vocab_size=vocab_size,
        max_len=max_len,
        d_model=DEFAULT_D_MODEL,
        n_layers=DEFAULT_N_LAYERS,
        n_heads=DEFAULT_N_HEADS,
        d_ff=DEFAULT_D_FF,
    ).to(device)

    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model"], strict=False)
        except Exception:
            pass

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    total_loss = 0.0
    steps_run = 0
    for step in range(steps):
        # random chunk of length max_len+1
        start = torch.randint(0, len(ids) - max_len - 1, (1,)).item()
        chunk = ids[start : start + max_len + 1]
        x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
        for b in range(1, batch_size):
            start_b = torch.randint(0, len(ids) - max_len - 1, (1,)).item()
            chunk_b = ids[start_b : start_b + max_len + 1]
            x = torch.cat([x, torch.tensor([chunk_b[:-1]], dtype=torch.long, device=device)], dim=0)
            y = torch.cat([y, torch.tensor([chunk_b[1:]], dtype=torch.long, device=device)], dim=0)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1), ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        steps_run += 1

    state_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab_size": vocab_size, "max_len": max_len}, ckpt_path)
    avg_loss = total_loss / steps_run if steps_run else 0.0
    return avg_loss, steps_run


def append_training_data(state_dir: Path, text: str) -> int:
    """Append LLM-generated text to lineage_training_data.txt. Returns number of lines appended."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / LINEAGE_TRAINING_DATA
    text = (text or "").strip()
    if not text:
        return 0
    lines = text.count("\n") + (1 if text else 0)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    return lines


def generate(
    state_dir: Path,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.85,
    max_len: int = DEFAULT_MAX_LEN,
    device: Optional[str] = None,
) -> str:
    """
    Run the trained child model on a prompt; return generated text (the child's reply).
    Returns empty string if checkpoint/vocab missing or on error.
    """
    state_dir = Path(state_dir)
    ckpt_path = state_dir / LINEAGE_CHILD_CHECKPOINT
    vocab_path = state_dir / LINEAGE_VOCAB
    if not ckpt_path.exists() or not vocab_path.exists():
        return ""
    try:
        vocab = _load_vocab(vocab_path)
        if not vocab:
            return ""
        rev_vocab = {int(v): k for k, v in vocab.items()}
    except Exception:
        return ""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        vocab_size = int(ckpt.get("vocab_size", len(vocab)))
        ckpt_max_len = int(ckpt.get("max_len", max_len))
    except Exception:
        return ""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LineageTransformer(
        vocab_size=vocab_size,
        max_len=ckpt_max_len,
        d_model=DEFAULT_D_MODEL,
        n_layers=DEFAULT_N_LAYERS,
        n_heads=DEFAULT_N_HEADS,
        d_ff=DEFAULT_D_FF,
    ).to(device)
    try:
        model.load_state_dict(ckpt["model"], strict=False)
    except Exception:
        return ""
    model.eval()
    unk = vocab.get("<unk>", 1)
    prompt_ids = _encode((prompt or "").strip(), vocab)
    if not prompt_ids:
        prompt_ids = [vocab.get("\n", 2)]
    # Truncate so we have room for generation
    ctx_len = min(len(prompt_ids), ckpt_max_len - max_new_tokens - 1)
    if ctx_len <= 0:
        ctx_len = min(len(prompt_ids), ckpt_max_len - 1)
    prompt_ids = prompt_ids[-ctx_len:]
    out_ids = list(prompt_ids)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([out_ids[-ckpt_max_len:]], dtype=torch.long, device=device)
            logits = model(x)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            if next_id == 0:
                break
            out_ids.append(next_id)
            if rev_vocab.get(next_id, "") == "\n" and len(out_ids) - len(prompt_ids) > 20:
                break
    new_ids = out_ids[len(prompt_ids):]
    return _decode(new_ids, rev_vocab).strip()


def reset_lineage_model(state_dir: Path, reset_vocab: bool = False) -> bool:
    """
    Wipe the lineage model checkpoint (and optionally vocab) to start fresh.
    Returns True if files were deleted, False if nothing to delete.
    """
    state_dir = Path(state_dir)
    ckpt_path = state_dir / LINEAGE_CHILD_CHECKPOINT
    vocab_path = state_dir / LINEAGE_VOCAB
    deleted = False
    try:
        if ckpt_path.exists():
            ckpt_path.unlink()
            deleted = True
        if reset_vocab and vocab_path.exists():
            vocab_path.unlink()
            deleted = True
    except Exception as e:
        print(f"Lineage reset error: {e}")
        return False
    return deleted
