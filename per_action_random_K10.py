"""Per-action scoring with random-direction control at layer 6.

Companion to per_action_scoring.py. Measures the rate at which the
model's recommended move changes when patching with a random unit
direction at matched norm to Delta_h_pin, on the same 500 test positions.

This anchors the 2.8% pin-direction recommended-move-change rate by
asking: how often does ANY large-magnitude perturbation along an
arbitrary direction change the recommended move? If random produces
~0.5%, pin's 2.8% is meaningfully specific at the move level. If
random produces >2%, pin's specificity at move level is weak.

Direct analog of the directional-specificity bucket-flip comparison
(pin 0.368 vs random 0.059), but at the recommended-move level.

Adapted from per_action_scoring.py.
"""

import functools
import json
import sys
import time
import warnings
from pathlib import Path

import chess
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
from searchless_chess.src.engines import engine as eng
from chess_pin.checkpoint_loader import load_parameters

warnings.filterwarnings('ignore', category=FutureWarning)

MODEL_SIZE = '270M'
CHECKPOINT_DIR = Path('/workspace/searchless_chess/checkpoints/270M')
NUM_LAYERS = 16
EMBEDDING_DIM = 1024
LAYER = 6
N_MEAN_PAIRS = 200
N_TEST_POSITIONS = 500
SEED = 42
K_RANDOM_DIRS = 10   # number of random directions to test

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/per_action_random_baseline_K10.json')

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


def build_action_sequences(board):
    """For a given board, returns:
        sequences: int32 array of shape (n_moves, 79) - one sequence per legal move
        sorted_moves: list of chess.Move corresponding to each row
    """
    sorted_moves = eng.get_ordered_legal_moves(board)
    if len(sorted_moves) == 0:
        return None, []
    legal_actions = np.array(
        [utils.MOVE_TO_ACTION[m.uci()] for m in sorted_moves],
        dtype=np.int32,
    )[:, None]

    tokenized_fen = tokenizer.tokenize(board.fen()).astype(np.int32)
    fen_batch = np.stack([tokenized_fen] * len(sorted_moves))
    dummy_col = np.zeros((len(sorted_moves), 1), dtype=np.int32)

    sequences = np.concatenate([fen_batch, legal_actions, dummy_col], axis=1)
    return sequences, sorted_moves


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

    _, bucket_values = utils.get_uniform_buckets_edges_values(num_buckets=128)
    bucket_values = np.array(bucket_values, dtype=np.float32)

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

    # ---- Phase 1: Compute Delta_h_pin to get target norm ----
    print(f"\nPhase 1: Computing Delta_h_pin at layer {LAYER} from "
          f"{N_MEAN_PAIRS} pairs (to get target norm)...")
    t0 = time.time()
    sample_tokens = jnp.array(
        np.concatenate([
            tokenizer.tokenize(pairs_df.iloc[0]['fen_pin']).astype(np.int32),
            np.zeros(2, dtype=np.int32),
        ])[None, :]
    )
    _ = forward_clean(params, sample_tokens)

    pin_acts, nopin_acts = [], []
    for idx in range(N_MEAN_PAIRS):
        row = pairs_df.iloc[idx]
        for fen_key, bucket in [('fen_pin', pin_acts), ('fen_no_pin', nopin_acts)]:
            t = np.concatenate([
                tokenizer.tokenize(row[fen_key]).astype(np.int32),
                np.zeros(2, dtype=np.int32),
            ])[None, :]
            _, acts = forward_clean(params, jnp.array(t))
            bucket.append(np.array(acts[LAYER][0]))

    delta_pin = np.mean(nopin_acts, axis=0) - np.mean(pin_acts, axis=0)
    target_norm = float(np.linalg.norm(delta_pin))
    print(f"  ||Delta_pin||_2 = {target_norm:.2f}, took {time.time()-t0:.1f}s")

    # ---- Phase 1b: Generate K random directions of matched norm ----
    print(f"\nPhase 1b: Generating {K_RANDOM_DIRS} random directions...")
    rng = np.random.default_rng(SEED)
    random_dirs = []
    shape = delta_pin.shape  # (79, D)
    for k in range(K_RANDOM_DIRS):
        v = rng.standard_normal(shape).astype(np.float32)
        v = v / np.linalg.norm(v) * target_norm
        random_dirs.append(v)
        print(f"  Random dir {k}: norm = {np.linalg.norm(v):.2f}")

    # ---- Phase 2: Per-action scoring on test positions, K patched runs each ----
    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_POSITIONS, len(pairs_df))
    actual_test = test_end - test_start

    # Track flips per random direction
    n_processed = 0
    n_skipped = 0
    flips_per_dir = [0] * K_RANDOM_DIRS

    # Warm JIT
    sample_board = chess.Board(pairs_df.iloc[test_start]['fen_pin'])
    seqs_warm, _ = build_action_sequences(sample_board)
    if seqs_warm is not None:
        seqs_jnp = jnp.array(seqs_warm)
        _, acts_warm = forward_clean(params, seqs_jnp)
        broadcast_delta = jnp.broadcast_to(
            jnp.array(random_dirs[0][None, :, :]), acts_warm[LAYER].shape
        )
        patched = acts_warm[LAYER] + broadcast_delta
        _ = forward_patched(params, seqs_jnp, LAYER, patched)
        print(f"  Warmed JIT for n_moves={seqs_warm.shape[0]}")

    print(f"\nPhase 2: Scoring {actual_test} positions per-action with "
          f"{K_RANDOM_DIRS} random directions each...")
    print(f"  Per position: 1 clean batched forward + {K_RANDOM_DIRS} patched batched forwards")

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pairs_df.iloc[idx]
        try:
            board = chess.Board(row['fen_pin'])
        except Exception:
            n_skipped += 1
            continue

        sequences_np, sorted_moves = build_action_sequences(board)
        if sequences_np is None or len(sorted_moves) < 2:
            n_skipped += 1
            continue

        sequences = jnp.array(sequences_np)

        # CLEAN forward
        log_probs_clean, acts_clean = forward_clean(params, sequences)
        last_log_probs_clean = np.array(log_probs_clean[:, -1])
        last_probs_clean = np.exp(last_log_probs_clean)
        win_probs_clean = last_probs_clean @ bucket_values
        clean_best_idx = int(np.argmax(win_probs_clean))

        n_processed += 1

        # PATCHED forward for each random direction
        for k in range(K_RANDOM_DIRS):
            d_jnp = jnp.array(random_dirs[k][None, :, :])
            patched_acts = acts_clean[LAYER] + d_jnp
            log_probs_patched = forward_patched(
                params, sequences, LAYER, patched_acts
            )
            last_log_probs_patched = np.array(log_probs_patched[:, -1])
            last_probs_patched = np.exp(last_log_probs_patched)
            win_probs_patched = last_probs_patched @ bucket_values
            patched_best_idx = int(np.argmax(win_probs_patched))
            if patched_best_idx != clean_best_idx:
                flips_per_dir[k] += 1

        done = i + 1
        if done % 25 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            current_rates = [f / max(n_processed, 1) for f in flips_per_dir]
            current_max = max(current_rates)
            current_mean = np.mean(current_rates)
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pos/sec, "
                  f"ETA {eta:.0f}s, "
                  f"current rand rates: mean={current_mean:.4f}, max={current_max:.4f}")

    rates = [f / max(n_processed, 1) for f in flips_per_dir]
    rand_mean = float(np.mean(rates))
    rand_std = float(np.std(rates))
    rand_max = float(np.max(rates))

    print(f"\n{'='*70}")
    print(f"PER-ACTION RANDOM-DIRECTION BASELINE (270M, layer {LAYER})")
    print(f"{'='*70}")
    print(f"  Positions processed: {n_processed} / {actual_test}")
    print(f"  Skipped: {n_skipped}")
    print(f"  Random-direction recommended-move change rates:")
    for k, r in enumerate(rates):
        print(f"    dir {k}: {flips_per_dir[k]}/{n_processed} = {r:.4f}")
    print(f"  Mean across {K_RANDOM_DIRS} dirs: {rand_mean:.4f}")
    print(f"  Std: {rand_std:.4f}")
    print(f"  Max: {rand_max:.4f}")
    print()
    print(f"Comparison:")
    print(f"  Pin direction:    0.0280  (14/500)")
    print(f"  Random mean:      {rand_mean:.4f}")
    print(f"  Pin/Random ratio: {0.028 / max(rand_mean, 1e-6):.2f}x")

    out = {
        'model': MODEL_SIZE,
        'layer': LAYER,
        'n_processed': n_processed,
        'n_skipped': n_skipped,
        'k_random_dirs': K_RANDOM_DIRS,
        'target_norm': target_norm,
        'random_flips_per_dir': flips_per_dir,
        'random_rates_per_dir': rates,
        'random_mean': rand_mean,
        'random_std': rand_std,
        'random_max': rand_max,
        'pin_rate_for_comparison': 0.028,
        'pin_to_random_ratio': float(0.028 / max(rand_mean, 1e-6)),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
