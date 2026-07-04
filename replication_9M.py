"""9M replication: dose-response at layer 7 + cross-layer patching at
layers 5/7 + norm-controlled follow-up. All on the same 500 held-out
pairs. Combines the experiments from dose_response.py,
cross_layer_patching.py, and norm_controlled.py for the 9M model.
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

# ---- 9M Config ----
MODEL_SIZE = '9M'
CHECKPOINT_DIR = Path('/workspace/searchless_chess/checkpoints/9M')
NUM_LAYERS = 8
EMBEDDING_DIM = 256

DIR_LAYER_A = 5   # 9M probe peak
DIR_LAYER_B = 7   # 9M patching peak
ALPHAS = [0.0, 0.5, 1.0, 2.0, 5.0]
N_MEAN_PAIRS = 200
N_TEST_PAIRS = 500

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/replication_9M.json')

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

    # ---- Phase 1: Compute Delta_h at L5 and L7 ----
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

    norm_A = float(np.linalg.norm(delta[DIR_LAYER_A]))
    norm_B = float(np.linalg.norm(delta[DIR_LAYER_B]))
    print(f"  ||DirL{DIR_LAYER_B}||/||DirL{DIR_LAYER_A}|| = "
          f"{norm_B/norm_A:.2f}")
    print(f"  Phase 1 took {time.time()-t0:.1f}s")

    delta_A_to_B = delta[DIR_LAYER_A] * (norm_B / norm_A)
    delta_B_to_A = delta[DIR_LAYER_B] * (norm_A / norm_B)

    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_PAIRS, len(pairs_df))
    actual_test = test_end - test_start

    sample = jnp.array(tok(pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    for patch_L in [DIR_LAYER_A, DIR_LAYER_B]:
        sample_patched = sample_acts[patch_L] + jnp.array(delta[patch_L][None, :, :])
        _ = forward_patched(params, sample, patch_L, sample_patched)

    # =====================================================================
    # PART A: Dose-response sweep at layer 7 (patching peak)
    # =====================================================================
    print(f"\n{'='*70}")
    print(f"PART A: Dose-response at layer {DIR_LAYER_B} on {actual_test} pairs")
    print(f"{'='*70}")
    print(f"  Alphas: {ALPHAS}")

    dose_results = {a: {'flips': 0, 'kl_divs': [], 'logit_diffs': []}
                    for a in ALPHAS}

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

        for alpha in ALPHAS:
            scaled_delta = alpha * delta[DIR_LAYER_B]
            patched_acts = acts_clean[DIR_LAYER_B] + jnp.array(scaled_delta[None, :, :])
            lp_patched = forward_patched(params, tokens, DIR_LAYER_B, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))

            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
            kl = float(np.sum(clean_probs * (clean_logprobs - patched_logprobs)))
            logit_diff = float(patched_logits[clean_argmax] - clean_top_logit)

            if patched_argmax != clean_argmax:
                dose_results[alpha]['flips'] += 1
            dose_results[alpha]['kl_divs'].append(kl)
            dose_results[alpha]['logit_diffs'].append(logit_diff)

        done = i + 1
        if done % 100 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # =====================================================================
    # PART B: Cross-layer patching, native + norm-matched
    # =====================================================================
    print(f"\n{'='*70}")
    print(f"PART B: Cross-layer + norm-controlled on {actual_test} pairs")
    print(f"{'='*70}")

    cross_conditions = [
        (f'DirL{DIR_LAYER_A} native @ L{DIR_LAYER_A}', delta[DIR_LAYER_A], DIR_LAYER_A),
        (f'DirL{DIR_LAYER_B} native @ L{DIR_LAYER_B}', delta[DIR_LAYER_B], DIR_LAYER_B),
        (f'DirL{DIR_LAYER_A} native @ L{DIR_LAYER_B}', delta[DIR_LAYER_A], DIR_LAYER_B),
        (f'DirL{DIR_LAYER_B} native @ L{DIR_LAYER_A}', delta[DIR_LAYER_B], DIR_LAYER_A),
        (f'DirL{DIR_LAYER_A} rescaled to ||L{DIR_LAYER_B}|| @ L{DIR_LAYER_B}', delta_A_to_B, DIR_LAYER_B),
        (f'DirL{DIR_LAYER_B} rescaled to ||L{DIR_LAYER_A}|| @ L{DIR_LAYER_A}', delta_B_to_A, DIR_LAYER_A),
    ]

    cross_results = {label: {'flips': 0, 'kl_divs': []}
                     for (label, _, _) in cross_conditions}

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pairs_df.iloc[idx]
        tokens = jnp.array(tok(row['fen_pin'])[None, :])

        lp_clean, acts_clean = forward_clean(params, tokens)
        clean_logits = np.array(lp_clean[0, -1])
        clean_argmax = int(np.argmax(clean_logits))
        clean_logprobs = clean_logits - np.logaddexp.reduce(clean_logits)
        clean_probs = np.exp(clean_logprobs)

        for (label, d, patch_L) in cross_conditions:
            patched_acts = acts_clean[patch_L] + jnp.array(d[None, :, :])
            lp_patched = forward_patched(params, tokens, patch_L, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))
            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
            kl = float(np.sum(clean_probs * (clean_logprobs - patched_logprobs)))

            if patched_argmax != clean_argmax:
                cross_results[label]['flips'] += 1
            cross_results[label]['kl_divs'].append(kl)

        done = i + 1
        if done % 100 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # =====================================================================
    # Summary
    # =====================================================================
    print(f"\n{'='*70}")
    print(f"9M REPLICATION RESULTS (N={actual_test})")
    print(f"{'='*70}")
    print(f"  ||Delta_L{DIR_LAYER_A}|| = {norm_A:.2f}")
    print(f"  ||Delta_L{DIR_LAYER_B}|| = {norm_B:.2f}  ({norm_B/norm_A:.1f}x ratio)")

    print(f"\n--- Dose-response at layer {DIR_LAYER_B} ---")
    print(f"{'alpha':>6} | {'flip rate':>10} | {'mean KL':>10}")
    print('-' * 35)
    out_dose = []
    for alpha in ALPHAS:
        flip_rate = dose_results[alpha]['flips'] / actual_test
        mean_kl = float(np.mean(dose_results[alpha]['kl_divs']))
        mean_logit_diff = float(np.mean(dose_results[alpha]['logit_diffs']))
        print(f"{alpha:>6.2f} | {flip_rate:>10.4f} | {mean_kl:>10.4f}")
        out_dose.append({
            'alpha': alpha,
            'flip_rate': float(flip_rate),
            'mean_kl': mean_kl,
            'mean_logit_diff': mean_logit_diff,
        })

    print(f"\n--- Cross-layer + norm-controlled ---")
    print(f"{'Condition':<55} | {'flip rate':>10} | {'mean KL':>10}")
    print('-' * 84)
    out_cross = []
    for (label, _, _) in cross_conditions:
        flip_rate = cross_results[label]['flips'] / actual_test
        mean_kl = float(np.mean(cross_results[label]['kl_divs']))
        print(f"{label:<55} | {flip_rate:>10.4f} | {mean_kl:>10.4f}")
        out_cross.append({
            'label': label,
            'flip_rate': float(flip_rate),
            'mean_kl': mean_kl,
        })

    out = {
        'model': MODEL_SIZE,
        'n_test': actual_test,
        'norm_A': norm_A,
        'norm_B': norm_B,
        'dir_layer_A': DIR_LAYER_A,
        'dir_layer_B': DIR_LAYER_B,
        'dose_response': out_dose,
        'cross_layer': out_cross,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
