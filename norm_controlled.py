"""Norm-controlled follow-up to cross_layer_patching.

The original cross-layer experiment found:
  DirL3@L6 (cross): 1.4% flips
  DirL6@L6 (own):   36.8% flips
  DirL6@L3 (cross): 70.2% flips
  DirL3@L3 (own):   15.6% flips

The directions have very different norms:
  ||Delta_L3|| = 143.5
  ||Delta_L6|| = 1094.2  (~7.6x larger)

Question: is the cross-layer asymmetry driven by the norm difference, or
by the *direction* itself? To test, we run two new conditions:

  (A) DirL3 rescaled to ||Delta_L6||, patched at L6.
      If this produces flips ≈ DirL6@L6 → asymmetry was magnitude-driven.
      If still ≈ 0% → directions are genuinely qualitatively different.

  (B) DirL6 rescaled to ||Delta_L3||, patched at L3.
      Symmetric check: if much smaller than the original DirL6@L3 (70.2%),
      then the L3-massive-flip-rate was magnitude-driven.

We also re-run the original DirL6@L6 and DirL3@L3 baselines so all four
conditions in this run share a single random seed and execution context.

Adapted from cross_layer_patching.py.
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

DIR_LAYER_A = 3
DIR_LAYER_B = 6
N_MEAN_PAIRS = 200
N_TEST_PAIRS = 500

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/norm_controlled.json')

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

    # ---- Phase 1: Compute Delta_h at L3 and L6 ----
    print(f"\nPhase 1: Computing Delta_h at layers {DIR_LAYER_A} and "
          f"{DIR_LAYER_B} from {N_MEAN_PAIRS} pairs...")
    t0 = time.time()
    pin_acts = {DIR_LAYER_A: [], DIR_LAYER_B: []}
    nopin_acts = {DIR_LAYER_A: [], DIR_LAYER_B: []}

    sample = jnp.array(tok(pairs_df.iloc[0]['fen_pin'])[None, :])
    _ = forward_clean(params, sample)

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

    # Construct norm-rescaled cross-layer directions
    norm_L3 = float(np.linalg.norm(delta[DIR_LAYER_A]))
    norm_L6 = float(np.linalg.norm(delta[DIR_LAYER_B]))

    # DirL3 scaled UP to ||DirL6|| — for use at layer 6
    delta_L3_scaled_to_L6 = delta[DIR_LAYER_A] * (norm_L6 / norm_L3)

    # DirL6 scaled DOWN to ||DirL3|| — for use at layer 3
    delta_L6_scaled_to_L3 = delta[DIR_LAYER_B] * (norm_L3 / norm_L6)

    print(f"\n  Built norm-rescaled directions:")
    print(f"    DirL3 rescaled to ||DirL6||={norm_L6:.2f}: "
          f"new ||.||={np.linalg.norm(delta_L3_scaled_to_L6):.2f}")
    print(f"    DirL6 rescaled to ||DirL3||={norm_L3:.2f}: "
          f"new ||.||={np.linalg.norm(delta_L6_scaled_to_L3):.2f}")

    # ---- Phase 2: Test 4 norm-controlled conditions ----
    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_PAIRS, len(pairs_df))
    actual_test = test_end - test_start

    # Conditions: (label, direction_vector, patch_layer)
    conditions = [
        ('DirL3 (native norm) @ L3',         delta[DIR_LAYER_A],          DIR_LAYER_A),
        ('DirL6 (native norm) @ L6',         delta[DIR_LAYER_B],          DIR_LAYER_B),
        ('DirL3 rescaled to ||L6|| @ L6',    delta_L3_scaled_to_L6,        DIR_LAYER_B),
        ('DirL6 rescaled to ||L3|| @ L3',    delta_L6_scaled_to_L3,        DIR_LAYER_A),
    ]

    # Compile patched once per layer
    sample = jnp.array(tok(pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    for patch_L in [DIR_LAYER_A, DIR_LAYER_B]:
        sample_patched = sample_acts[patch_L] + jnp.array(delta[patch_L][None, :, :])
        _ = forward_patched(params, sample, patch_L, sample_patched)

    print(f"\nPhase 2: Norm-controlled patching on {actual_test} pairs...")

    results = {label: {'flips': 0, 'kl_divs': [], 'logit_diffs': []}
               for (label, _, _) in conditions}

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

        for (label, d, patch_L) in conditions:
            patched_acts = acts_clean[patch_L] + jnp.array(d[None, :, :])
            lp_patched = forward_patched(params, tokens, patch_L, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))

            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)

            kl = float(np.sum(
                clean_probs * (clean_logprobs - patched_logprobs)
            ))
            logit_diff = float(patched_logits[clean_argmax] - clean_top_logit)

            if patched_argmax != clean_argmax:
                results[label]['flips'] += 1
            results[label]['kl_divs'].append(kl)
            results[label]['logit_diffs'].append(logit_diff)

        done = i + 1
        if done % 50 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # ---- Summary ----
    print(f"\n{'='*78}")
    print(f"NORM-CONTROLLED CROSS-LAYER PATCHING ({MODEL_SIZE}, N={actual_test})")
    print(f"{'='*78}")
    print(f"  ||Delta_L3|| = {norm_L3:.2f}")
    print(f"  ||Delta_L6|| = {norm_L6:.2f}  ({norm_L6/norm_L3:.1f}x larger)")
    print()
    print(f"{'Condition':<40} | {'flip rate':>10} | {'mean KL':>10}")
    print('-' * 67)

    out = {
        'model': MODEL_SIZE,
        'n_test': actual_test,
        'norm_L3': norm_L3,
        'norm_L6': norm_L6,
        'conditions': [],
    }
    for (label, _, _) in conditions:
        flip_rate = results[label]['flips'] / actual_test
        mean_kl = float(np.mean(results[label]['kl_divs']))
        mean_logit_diff = float(np.mean(results[label]['logit_diffs']))
        print(f"{label:<40} | {flip_rate:>10.4f} | {mean_kl:>10.4f}")
        out['conditions'].append({
            'label': label,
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
    print("  Compare 'DirL3 rescaled to ||L6|| @ L6' against 'DirL6 native @ L6':")
    print("    If close (within ~0.10) → magnitude story (directions similar)")
    print("    If much smaller        → direction story (directions differ)")
    print()
    print("  Compare 'DirL6 rescaled to ||L3|| @ L3' against 'DirL3 native @ L3':")
    print("    Same logic, symmetric check.")


if __name__ == '__main__':
    main()
