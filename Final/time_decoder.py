#!/usr/bin/env python3
"""Measure a small causal decoder's CPU training throughput on synthetic tokens."""
import argparse
import json
from pathlib import Path
import platform
import resource
import sys
import time

import torch
from torch import nn


class TinyDecoder(nn.Module):
    """Use causal self-attention, learned positions, and next-token logits."""

    def __init__(self, vocabulary, context, width, layers, heads, ffn_width):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary, width)
        self.positions = nn.Embedding(context, width)
        layer = nn.TransformerEncoderLayer(width, heads, ffn_width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocabulary, bias=False)
        self.register_buffer('position_ids', torch.arange(context))
        self.register_buffer('causal_mask', torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, tokens):
        hidden = self.tokens(tokens) + self.positions(self.position_ids)
        return self.head(self.norm(self.blocks(hidden, mask=self.causal_mask, is_causal=True)))


def run_pilot():
    """Time forward, backward and AdamW steps, excluding warmup and data creation."""
    torch.set_num_threads(1)
    torch.manual_seed(202627)
    vocabulary, context, width, layers, heads, ffn_width = 2048, 128, 128, 2, 4, 512
    batch_size, warmup, steps = 4, 5, 40
    model = TinyDecoder(vocabulary, context, width, layers, heads, ffn_width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batches = torch.randint(vocabulary, (warmup + steps, batch_size, context + 1))

    def train_step(batch):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        return loss.detach()

    for batch in batches[:warmup]:
        train_step(batch)
    start = time.perf_counter()
    for batch in batches[warmup:]:
        loss = train_step(batch)
    elapsed = time.perf_counter() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak_rss *= 1024  # Linux reports KiB, macOS reports bytes.
    assert torch.isfinite(loss).item()
    return {
        'workload': 'Causal next-token training on independently sampled synthetic token IDs',
        'platform': platform.platform(), 'machine': platform.machine(),
        'device': 'CPU', 'cpu_threads': torch.get_num_threads(),
        'python': platform.python_version(), 'torch': str(torch.__version__), 'seed': 202627,
        'vocabulary': vocabulary, 'context': context, 'hidden_width': width, 'layers': layers,
        'heads': heads, 'ffn_width': ffn_width, 'batch_size': batch_size,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'warmup_steps': warmup, 'timed_steps': steps, 'seconds': elapsed,
        'tokens_per_second': steps * batch_size * context / elapsed,
        'peak_process_rss_mib': peak_rss / 1024**2,
        'final_loss': loss.item(),
    }


def main():
    """Write the pilot's measured timings, configuration and process memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(run_pilot(), indent=2, allow_nan=False)
    args.output.write_text(payload + '\n')
    print(payload)


if __name__ == '__main__':
    main()
