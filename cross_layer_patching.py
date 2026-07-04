"""Cross-layer patching: does the layer-3 pin direction, when applied at
layer 6, produce comparable behavioral effects to the layer-6 direction?

Two interpretations of the probe-causation gap:

  (A) Pin information is *written* into the residual stream at layer 3
      (where probes peak) and *read* by downstream circuits at layer 6
      (where intervention has the strongest effect on output). Under
      this hypothesis, the layer-3 direction patched into the layer-6
      activation should produce a substantial flip rate, since the
      direction we're injecting is the same direction that downstream
      circuits read.

  (B) The layer-6 direction is qualitatively different from the layer-3
      direction (e.g., a partially-rotated copy that interacts with the
      action-value head differently). Under this hypothesis, the layer-3
      direction patched at layer 6 should be markedly less effective
      than the layer-6 direction patched at layer 6.

We run four conditions on the same 500 held-out pairs:
  1. Layer-3 direction at layer 3 (own-layer baseline, the probe peak)
  2. Layer-6 direction at layer 6 (own-layer baseline, the patching peak)
  3. Layer-3 direction at layer 6 (cross-layer test)
  4. Layer-6 direction at layer 3 (cross-layer test, reverse direction)

If condition 3 ≈ condition 2, hypothesis (A) is supported. If condition 3
is much smaller, hypothesis (B) is supported. Condition 4 provides the
symmetric check.

The directions are NOT scaled to a common norm — we keep each at its
natural ||Delta_h_layer|| since the layers' residual streams may have
different scales.

Adapted from run_patching_final.py.
"""

import functools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrandom
import haiku as hk
import pandas as pd

sys.path.insert(0, '/workspace')
sys.path.insert(0, '/workspace/chess-pin-interp')
sys.path.insert(0, '/workspace/searchless_chess')

from searchless_chess.src import transformer, tokenizer, utils
from chess_pin.checkpoint_loader import load_parameters

warnings.filterwarnings('ignore', category=FutureWarning)

# ---- Config ----
MODEL_SIZE = '270M'
CHECKPOINT_DIR = Path('/workspace/searchless_chess/checkpoints/270M')
NUM_LAYERS = 16
EMBEDDING_DIM = 1024

DIR_LAYER_A = 3   # probe peak
DIR_LAYER_B = 6   # patching peak
PATCH_LAYERS = [DIR_LAYER_A, DIR_LAYER_B]
N_MEAN_PAIRS = 200
N_TEST_PAIRS = 500

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/cross_layer_patching.json')

config = transformer.TransformerConfig(
    vocab_size=utils.NUM_ACTIONS,
    output_size=128,
    pos_encodings=transformer.PositionalEncodings.LEARNED,
    max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2,
    num_heads=8,
    num_layers=NUM_LAYERS,
    embedding_dim=EMBEDDING_DIM,
    apply_post_ln=True,
    apply_qk_layernorm=False,
    use_causal_mask=False,
)


def tok(fen):
    t = np.array(tokenizer.tokenize(fen))
    return np.concatenate([t, np.zeros(2, dtype=t.dtype)])


def main():
    print(f"Loading {MODEL_SIZE} model...")
    predictor = transformer.build_transformer_predictor(config=config)
    dummy = predictor.initial_params(
        rng=jrandom.PRNGKey(0),
        targets=np.zeros((1, 1), dtype=np.uint32),
    )
    params = load_parameters(
        checkpoint_dir=str(CHECKPOINT_DIR),
        params=dummy, use_ema_params=True, step=-1,
    )
    print("  Loaded.")

    hk_model = hk.transform(
        functools.partial(transformer.transformer_decoder, config=config)
    )

    @jax.jit
    def forward_clean(params, tokens):
        return hk_model.apply(params, None, tokens, return_activations=True)

    @functools.partial(jax.jit, static_argnames=('patch_layer',))
    def forward_patched(params, tokens, patch_layer, patch_acts):
        return hk_model.apply(
            params, None, tokens, return_activations=False,
            patch_layer=patch_layer, patch_activations=patch_acts,
        )

    pairs_df = pd.read_parquet(PAIRS_PATH)

    # ---- Phase 1: Compute Delta_h at each direction layer ----
    print(f"\nPhase 1: Computing Delta_h at layers {[DIR_LAYER_A, DIR_LAYER_B]} "
          f"from {N_MEAN_PAIRS} pairs...")
    t0 = time.time()
    pin_acts = {DIR_LAYER_A: [], DIR_LAYER_B: []}
    nopin_acts = {DIR_LAYER_A: [], DIR_LAYER_B: []}

    sample = jnp.array(tok(pairs_df.iloc[0]['fen_pin'])[None, :])
    _ = forward_clean(params, sample)  # warm JIT

    for idx in range(min(N_MEAN_PAIRS, len(pairs_df))):
        row = pairs_df.iloc[idx]
        _, ap = forward_clean(params, jnp.array(tok(row['fen_pin'])[None, :]))
        _, an = forward_clean(params, jnp.array(tok(row['fen_no_pin'])[None, :]))
        for L in [DIR_LAYER_A, DIR_LAYER_B]:
            pin_acts[L].append(np.array(ap[L][0]))
            nopin_acts[L].append(np.array(an[L][0]))

    delta = {}
    for L in [DIR_LAYER_A, DIR_LAYER_B]:
        d = np.mean(nopin_acts[L], axis=0) - np.mean(pin_acts[L], axis=0)
        delta[L] = d
        print(f"  Layer {L}: ||Delta_h||_2 = {np.linalg.norm(d):.2f}")
    print(f"  Phase 1 took {time.time()-t0:.1f}s")

    # ---- Phase 2: Test all 4 conditions ----
    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_PAIRS, len(pairs_df))
    actual_test = test_end - test_start

    # Compile patched at both layers
    sample = jnp.array(tok(pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    for patch_L in PATCH_LAYERS:
        sample_patched = sample_acts[patch_L] + jnp.array(delta[patch_L][None, :, :])
        _ = forward_patched(params, sample, patch_L, sample_patched)

    print(f"\nPhase 2: Cross-layer patching on {actual_test} pairs")
    print(f"  Conditions: 4 (DirL3@L3, DirL6@L6, DirL3@L6, DirL6@L3)")

    # conditions: (dir_layer, patch_layer) -> {'flips', 'kl_divs', 'logit_diffs'}
    conditions = [
        (DIR_LAYER_A, DIR_LAYER_A),  # baseline: probe-peak own
        (DIR_LAYER_B, DIR_LAYER_B),  # baseline: patching-peak own
        (DIR_LAYER_A, DIR_LAYER_B),  # cross: probe direction at patching layer
        (DIR_LAYER_B, DIR_LAYER_A),  # cross reverse
    ]
    results = {c: {'flips': 0, 'kl_divs': [], 'logit_diffs': []}
               for c in conditions}

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pairs_df.iloc[idx]
        tokens = jnp.array(tok(row['fen_pin'])[None, :])

        lp_clean, acts_clean = forward_clean(params, tokens)
        clean_logits = np.array(lp_clean[0, -1])
        clean_argmax = int(np.argmax(clean_logits))
        clean_top_logit = float(clean_logits[clean_argmax])
        clean_logprobs = clean_logits - np.logaddexp.reduce(clean_logits)
        clean_probs = np.exp(clean_logprobs)

        for (dir_L, patch_L) in conditions:
            d = delta[dir_L]
            # Patch direction at patch_L. Both directions have shape (79, D),
            # so this works because the residual stream dim is the same
            # across all layers in a transformer.
            patched_acts = acts_clean[patch_L] + jnp.array(d[None, :, :])
            lp_patched = forward_patched(params, tokens, patch_L, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))

            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
            patched_probs = np.exp(patched_logprobs)

            kl = float(np.sum(
                clean_probs * (clean_logprobs - patched_logprobs)
            ))
            logit_diff = float(patched_logits[clean_argmax] - clean_top_logit)

            if patched_argmax != clean_argmax:
                results[(dir_L, patch_L)]['flips'] += 1
            results[(dir_L, patch_L)]['kl_divs'].append(kl)
            results[(dir_L, patch_L)]['logit_diffs'].append(logit_diff)

        done = i + 1
        if done % 50 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"CROSS-LAYER PATCHING ({MODEL_SIZE}, N={actual_test})")
    print(f"{'='*70}")
    print(f"  Direction layer A = {DIR_LAYER_A} (probe peak)")
    print(f"  Direction layer B = {DIR_LAYER_B} (patching peak)")
    print()
    print(f"{'Condition':<24} | {'flip rate':>10} | {'mean KL':>10} | "
          f"{'logit diff':>11}")
    print('-' * 65)

    out = {
        'model': MODEL_SIZE,
        'n_test': actual_test,
        'dir_layer_a': DIR_LAYER_A,
        'dir_layer_b': DIR_LAYER_B,
        'conditions': [],
    }
    cond_labels = {
        (DIR_LAYER_A, DIR_LAYER_A): f'DirL{DIR_LAYER_A}@L{DIR_LAYER_A} (own-layer)',
        (DIR_LAYER_B, DIR_LAYER_B): f'DirL{DIR_LAYER_B}@L{DIR_LAYER_B} (own-layer)',
        (DIR_LAYER_A, DIR_LAYER_B): f'DirL{DIR_LAYER_A}@L{DIR_LAYER_B} (cross)',
        (DIR_LAYER_B, DIR_LAYER_A): f'DirL{DIR_LAYER_B}@L{DIR_LAYER_A} (cross)',
    }
    for c in conditions:
        flip_rate = results[c]['flips'] / actual_test
        mean_kl = float(np.mean(results[c]['kl_divs']))
        mean_logit_diff = float(np.mean(results[c]['logit_diffs']))
        print(f"{cond_labels[c]:<24} | {flip_rate:>10.4f} | "
              f"{mean_kl:>10.4f} | {mean_logit_diff:>+11.4f}")
        out['conditions'].append({
            'direction_layer': c[0],
            'patch_layer': c[1],
            'label': cond_labels[c],
            'flip_rate': float(flip_rate),
            'mean_kl': mean_kl,
            'mean_logit_diff': mean_logit_diff,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")
    print()
    print("Interpretation:")
    print("  If DirL3@L6 (cross) ≈ DirL6@L6 (own-layer):")
    print("    → 'written early, read at L6' hypothesis supported")
    print("  If DirL3@L6 (cross) << DirL6@L6 (own-layer):")
    print("    → directions are qualitatively different across layers")


if __name__ == '__main__':
    main()
