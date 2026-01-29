"""
2-head block (prediction + retrodiction) with a compressed memory state m_t
and a controller gate g_t that mixes the two contexts.

- Prediction head: standard causal self-attention over tokens (short context).
- Retrodiction head: attention over learned "memory tokens" derived from a memory vector m_t.
- Memory update: GRUCell per time-step 

Testing sumptions:
- Works with variable-length sequences (pad + attention mask).
- Retrodiction objective is self-supervised via "history corruption" (mask some past tokens).
"""
from dataclasses import dataclass
import math
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Utility: causal mask builder
# ----------------------------
def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    """
    Returns attention mask of shape [T, T] with True where attention is allowed.
    True = keep, False = mask out.
    """
    return torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))


def make_key_padding_mask(input_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """
    input_ids: [B, T]
    returns key_padding_mask: [B, T] where True indicates token is PAD (to be masked)
    """
    return (input_ids == pad_id)


# ----------------------------
# Core building blocks
# ----------------------------
class MemoryTokenProjector(nn.Module):
    """
    Turns a memory vector m_t ∈ R^{d_m} into L_m "memory tokens" ∈ R^{L_m × d}.
    Think of it as a learned scratchpad/unrolled summary.

    Inputs:
      m: [B, d_m]
    Outputs:
      mem_tokens: [B, L_m, d]
    """
    def __init__(self, d_m: int, d_model: int, L_m: int):
        super().__init__()
        self.d_m = d_m
        self.d_model = d_model
        self.L_m = L_m
        self.proj = nn.Sequential(
            nn.Linear(d_m, d_model * L_m),
            nn.GELU(),
            nn.Linear(d_model * L_m, d_model * L_m),
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        B = m.size(0)
        out = self.proj(m)                 # [B, L_m*d]
        out = out.view(B, self.L_m, self.d_model)
        return out


class TwoHeadMemoryBlock(nn.Module):
    """
    One transformer-like block with:
      - pred_attn: causal self-attention over token states
      - retro_attn: attention over memory tokens
      - gate: mixes pred and retro contexts
      - FFN
      - memory update per time-step with GRUCell

    Shapes:
      input x: [B, T] token IDs
      embeddings -> h: [B, T, d]
      memory state m: [B, d_m]
    """
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        d_m: int = 256,
        L_m: int = 8,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_T: int = 2048,
    ):
        super().__init__()
        assert d_m > 0 and d_model > 0 and L_m > 0
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.d_m = d_m
        self.L_m = L_m
        self.n_heads = n_heads

        # Token + position embeddings
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_T, d_model)

        # Layer norms
        self.ln0 = nn.LayerNorm(d_model)
        self.ln_attn = nn.LayerNorm(d_model)
        self.ln_ffn = nn.LayerNorm(d_model)

        # Attention modules
        # We'll use nn.MultiheadAttention in batch-first mode.
        self.pred_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.retro_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # Gate: g_t = sigmoid(W_g h_t), applied elementwise across feature dim
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        self.attn_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

        # Memory tokens (from m_t)
        self.mem_tok = MemoryTokenProjector(d_m=d_m, d_model=d_model, L_m=L_m)

        # Memory update: GRUCell: m_{t+1} = GRU(m_t, h'_t)
        self.mem_update = nn.GRUCell(input_size=d_model, hidden_size=d_m)

        # LM head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        m0: Optional[torch.Tensor] = None,
        attention_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        input_ids: [B, T]
        m0: initial memory [B, d_m] (if None => zeros)
        attention_pad_mask: [B, T] True for PAD tokens (masked out in pred attention)

        Returns:
          logits: [B, T, vocab_size]
          mT: final memory [B, d_m]
        """
        device = input_ids.device
        B, T = input_ids.shape

        if attention_pad_mask is None:
            attention_pad_mask = make_key_padding_mask(input_ids, self.pad_id)  # [B, T]

        if m0 is None:
            m = torch.zeros(B, self.d_m, device=device)
        else:
            m = m0

        # Embed tokens + positions
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)  # [B, T]
        h = self.tok_emb(input_ids) + self.pos_emb(pos)                 # [B, T, d]
        h = self.ln0(h)

        # ---- Attention block (vectorized over time for pred; memory updated sequentially) ----
        # Prediction context: causal self-attention over tokens
        # attn_mask for MultiheadAttention: float/bool mask where True masks positions OUT.
        # Next update implememt bool mask where True = disallow; invert causal keep mask.
        keep = causal_mask(T, device=device)       # [T, T] True allow
        attn_mask = ~keep                          # [T, T] True disallow

        # pred_attn expects key_padding_mask where True means "ignore"
        pred_ctx, _ = self.pred_attn(
            query=h,
            key=h,
            value=h,
            attn_mask=attn_mask,
            key_padding_mask=attention_pad_mask,
            need_weights=False,
        )  # [B, T, d]

        # Retrodiction context: for each t we get memory tokens from current m_t
        
        retro_ctx_list = []
        for t in range(T):
            # memory tokens from current m: [B, L_m, d]
            mem_tokens = self.mem_tok(m)
            # query token: [B, 1, d]
            q = h[:, t:t+1, :]
            # retro attention over mem tokens
            retro_ctx_t, _ = self.retro_attn(
                query=q,
                key=mem_tokens,
                value=mem_tokens,
                need_weights=False,
            )  # [B, 1, d]
            retro_ctx_list.append(retro_ctx_t)

            # We'll update memory after we compute the combined (post-attn) representation.
            # But we haven't combined yet, so stash retro_ctx for now and update later.
        retro_ctx = torch.cat(retro_ctx_list, dim=1)  # [B, T, d]

        # Gate + mix
        g = self.gate(h)  # [B, T, d], values in [0,1]
        ctx = g * pred_ctx + (1.0 - g) * retro_ctx   # [B, T, d]

        # Residual + projection
        h2 = h + self.drop(self.attn_out(ctx))
        h2 = self.ln_attn(h2)

        # Now that we have h2, update memory sequentially
        for t in range(T):
            # If token is PAD, don't update memory (optional stability)
            is_pad = attention_pad_mask[:, t]  # [B]
            if is_pad.any():
                # update only non-pad rows
                if (~is_pad).any():
                    m_new = self.mem_update(h2[~is_pad, t, :], m[~is_pad, :])
                    m = m.clone()
                    m[~is_pad, :] = m_new
            else:
                m = self.mem_update(h2[:, t, :], m)

        # FFN + residual
        h3 = h2 + self.ffn(h2)
        h3 = self.ln_ffn(h3)

        logits = self.lm_head(h3)  # [B, T, V]
        return logits, m


# ----------------------------
# Retrodiction corruption task
# ----------------------------
def corrupt_history_tokens(
    input_ids: torch.Tensor,
    pad_id: int,
    mask_id: int,
    corruption_prob: float = 0.15,
    max_corrupt_span: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Corrupts some tokens in the *history* (not the final token) by masking random spans.
    Returns:
      corrupted_input_ids: [B, T]
      retro_targets: [B, T] where target token IDs are original tokens for corrupted positions,
                    and pad_id elsewhere (ignored in loss).
    """
    B, T = input_ids.shape
    corrupted = input_ids.clone()
    targets = torch.full_like(input_ids, pad_id)

    for b in range(B):
        # do not corrupt PADs
        valid_positions = (input_ids[b] != pad_id).nonzero(as_tuple=False).flatten().tolist()
        if len(valid_positions) <= 2:
            continue

        # we won't corrupt the very last non-pad token (keep prediction target intact)
        last_pos = valid_positions[-1]
        candidates = [p for p in valid_positions if p < last_pos]

        # sample span starts
        for p in candidates:
            if random.random() < corruption_prob:
                span = random.randint(1, max_corrupt_span)
                for k in range(span):
                    idx = p + k
                    if idx >= last_pos:
                        break
                    if input_ids[b, idx].item() == pad_id:
                        break
                    targets[b, idx] = input_ids[b, idx]
                    corrupted[b, idx] = mask_id

    return corrupted, targets


# ----------------------------
# Losses
# ----------------------------
def next_token_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    logits: [B, T, V]
    input_ids: [B, T]
    Next-token target: y_t = x_{t+1}, so shift left.
    Ignore loss where target is PAD.
    """
    B, T, V = logits.shape
    if T < 2:
        return torch.tensor(0.0, device=logits.device)

    pred = logits[:, :-1, :]            # [B, T-1, V]
    target = input_ids[:, 1:]           # [B, T-1]
    loss = F.cross_entropy(
        pred.reshape(-1, V),
        target.reshape(-1),
        ignore_index=pad_id,
    )
    return loss

def retrodiction_loss(
    logits: torch.Tensor,
    retro_targets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    logits: [B, T, V]
    retro_targets: [B, T] with true token IDs at corrupted positions, pad_id elsewhere
    """
    B, T, V = logits.shape
    loss = F.cross_entropy(
        logits.reshape(-1, V),
        retro_targets.reshape(-1),
        ignore_index=pad_id,
    )
    return loss


# ----------------------------
# Minimal training loop skeleton
# ----------------------------
@dataclass
class TrainConfig:
    vocab_size: int
    pad_id: int
    mask_id: int
    d_model: int = 256
    d_m: int = 256
    L_m: int = 8
    n_heads: int = 4
    dropout: float = 0.1
    max_T: int = 512

    lr: float = 3e-4
    steps: int = 2000
    batch_size: int = 8
    T: int = 128

    retro_weight: float = 0.5
    corruption_prob: float = 0.15


def fake_batch(cfg: TrainConfig, device: torch.device) -> torch.Tensor:
    """
    Produces a fake batch of token IDs for testing.
    Replace with your dataloader.
    """
    # Random lengths
    lengths = torch.randint(low=16, high=cfg.T + 1, size=(cfg.batch_size,), device=device)
    x = torch.full((cfg.batch_size, cfg.T), cfg.pad_id, device=device, dtype=torch.long)
    for b in range(cfg.batch_size):
        L = lengths[b].item()
        # avoid PAD and MASK IDs in random stream by sampling from a subrange
        # (you should adapt for your tokenizer)
        tokens = torch.randint(low=3, high=cfg.vocab_size, size=(L,), device=device)
        x[b, :L] = tokens
    return x


def train_minimal(cfg: TrainConfig, device: Optional[str] = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = TwoHeadMemoryBlock(
        vocab_size=cfg.vocab_size,
        pad_id=cfg.pad_id,
        d_model=cfg.d_model,
        d_m=cfg.d_m,
        L_m=cfg.L_m,
        n_heads=cfg.n_heads,
        dropout=cfg.dropout,
        max_T=cfg.max_T,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    model.train()
    m0 = None  # you can persist memory across batches if you want, but start with None for sanity

    for step in range(1, cfg.steps + 1):
        input_ids = fake_batch(cfg, device)  # [B, T]
        attn_pad_mask = make_key_padding_mask(input_ids, cfg.pad_id)  # [B, T]

        # Corrupt history for retrodiction
        corrupted_ids, retro_targets = corrupt_history_tokens(
            input_ids=input_ids,
            pad_id=cfg.pad_id,
            mask_id=cfg.mask_id,
            corruption_prob=cfg.corruption_prob,
            max_corrupt_span=8,
        )

        logits, mT = model(corrupted_ids, m0=m0, attention_pad_mask=attn_pad_mask)

        lp = next_token_loss(logits, input_ids, cfg.pad_id)
        lr_ = retrodiction_loss(logits, retro_targets, cfg.pad_id)
        loss = lp + cfg.retro_weight * lr_

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # For now, do NOT carry memory across batches; it can destabilize early training.
        m0 = None

        if step % 50 == 0:
            print(
                f"step {step:5d} | loss {loss.item():.4f} | "
                f"pred {lp.item():.4f} | retro {lr_.item():.4f}"
            )

    return model


if __name__ == "__main__":
    # Example config
    cfg = TrainConfig(
        vocab_size=5000,
        pad_id=0,
        mask_id=1,
        steps=300,
        batch_size=4,
        T=64,
        max_T=256,
        d_model=192,
        d_m=192,
        L_m=8,
        n_heads=4,
        retro_weight=0.4,
    )
    train_minimal(cfg)
