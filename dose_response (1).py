"""Dose-response sweep for activation patching at the causal-peak layer.

Patches at layer 6 (270M causal peak) using alpha * Delta_h for
alpha in {0, 0.5, 1, 2, 5}. If the pin direction is causally specific,
flip rate should be roughly monotonic in alpha. If the curve is flat or
non-monotonic, the directional claim is weaker than the K=10 random-
direction control already supports.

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

LAYER = 6                     # the causal peak
ALPHAS = [0.0, 0.5, 1.0, 2.0, 5.0]
N_MEAN_PAIRS = 200
N_TEST_PAIRS = 500

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/dose_response.json')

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

    # ---- Phase 1: Compute Delta_h at layer LAYER ----
    print(f"\nPhase 1: Computing Delta_h at layer {LAYER} from "
          f"{N_MEAN_PAIRS} pairs...")
    t0 = time.time()
    pin_acts, nopin_acts = [], []
    sample = jnp.array(tok(pairs_df.iloc[0]['fen_pin'])[None, :])
    _ = forward_clean(params, sample)  # warm JIT
    for idx in range(min(N_MEAN_PAIRS, len(pairs_df))):
        row = pairs_df.iloc[idx]
        _, ap = forward_clean(params, jnp.array(tok(row['fen_pin'])[None, :]))
        _, an = forward_clean(params, jnp.array(tok(row['fen_no_pin'])[None, :]))
        pin_acts.append(np.array(ap[LAYER][0]))
        nopin_acts.append(np.array(an[LAYER][0]))
    delta = np.mean(nopin_acts, axis=0) - np.mean(pin_acts, axis=0)
    print(f"  ||delta||_2 = {np.linalg.norm(delta):.2f}, "
          f"took {time.time()-t0:.1f}s")

    # ---- Phase 2: Test patching at each alpha ----
    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_PAIRS, len(pairs_df))
    actual_test = test_end - test_start

    # Compile patched
    sample = jnp.array(tok(pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    sample_patched = sample_acts[LAYER] + jnp.array(delta[None, :, :])
    _ = forward_patched(params, sample, LAYER, sample_patched)  # warm JIT

    print(f"\nPhase 2: Sweeping alpha at layer {LAYER} on {actual_test} pairs...")
    print(f"  Alphas: {ALPHAS}")
    print(f"  Total forward passes: {actual_test} clean + "
          f"{actual_test * len(ALPHAS)} patched")

    # results: alpha -> {'flips': int, 'kl_divs': list, 'logit_diffs': list}
    results = {a: {'flips': 0, 'kl_divs': [], 'logit_diffs': []}
               for a in ALPHAS}

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pairs_df.iloc[idx]
        tokens = jnp.array(tok(row['fen_pin'])[None, :])

        lp_clean, acts_clean = forward_clean(params, tokens)
        clean_logits = np.array(lp_clean[0, -1])
        clean_argmax = int(np.argmax(clean_logits))
        clean_top_logit = float(clean_logits[clean_argmax])
        # Convert to probability for KL divergence
        clean_logprobs = clean_logits - np.logaddexp.reduce(clean_logits)
        clean_probs = np.exp(clean_logprobs)

        for alpha in ALPHAS:
            scaled_delta = alpha * delta
            patched_acts = acts_clean[LAYER] + jnp.array(scaled_delta[None, :, :])
            lp_patched = forward_patched(params, tokens, LAYER, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))

            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
            patched_probs = np.exp(patched_logprobs)

            # KL(clean || patched) — same as run_patching_final.py
            kl = float(np.sum(
                clean_probs * (clean_logprobs - patched_logprobs)
            ))
            logit_diff = float(patched_logits[clean_argmax] - clean_top_logit)

            if patched_argmax != clean_argmax:
                results[alpha]['flips'] += 1
            results[alpha]['kl_divs'].append(kl)
            results[alpha]['logit_diffs'].append(logit_diff)

        done = i + 1
        if done % 50 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"DOSE-RESPONSE SWEEP at layer {LAYER}, N={actual_test}")
    print(f"{'='*70}")
    print(f"{'alpha':>6} | {'flip rate':>10} | {'mean KL':>10} | {'logit diff':>11}")
    print('-' * 50)

    out = {
        'model': MODEL_SIZE,
        'layer': LAYER,
        'n_test': actual_test,
        'alphas': ALPHAS,
        'results': [],
    }
    for alpha in ALPHAS:
        flip_rate = results[alpha]['flips'] / actual_test
        mean_kl = float(np.mean(results[alpha]['kl_divs']))
        mean_logit_diff = float(np.mean(results[alpha]['logit_diffs']))
        print(f"{alpha:>6.2f} | {flip_rate:>10.4f} | {mean_kl:>10.4f} | "
              f"{mean_logit_diff:>+11.4f}")
        out['results'].append({
            'alpha': alpha,
            'flip_rate': float(flip_rate),
            'mean_kl': mean_kl,
            'mean_logit_diff': mean_logit_diff,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
