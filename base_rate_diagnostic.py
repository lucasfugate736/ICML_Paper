"""Base-rate diagnostic: how often does the recommended move differ
between fen_pin and fen_no_pin in the test set, without any patching?

This anchors the 2.8% per-action result: if the natural recommended-
move change rate between paired positions is ~10%, the 2.8% means
patching recovers ~28% of the natural effect. If natural rate is ~50%,
2.8% is much smaller. Without this anchor, the 2.8% is uninterpretable.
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
N_TEST_POSITIONS = 500
TEST_START = 200

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/base_rate_diagnostic.json')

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


def get_recommended_move(board, params, hk_model_apply, bucket_values):
    """Returns the model's recommended move via per-action scoring."""
    sorted_moves = eng.get_ordered_legal_moves(board)
    if len(sorted_moves) == 0:
        return None
    legal_actions = np.array(
        [utils.MOVE_TO_ACTION[m.uci()] for m in sorted_moves],
        dtype=np.int32,
    )[:, None]
    tokenized_fen = tokenizer.tokenize(board.fen()).astype(np.int32)
    fen_batch = np.stack([tokenized_fen] * len(sorted_moves))
    dummy_col = np.zeros((len(sorted_moves), 1), dtype=np.int32)
    sequences = np.concatenate([fen_batch, legal_actions, dummy_col], axis=1)
    sequences = jnp.array(sequences)

    log_probs = hk_model_apply(params, sequences)
    last_log_probs = np.array(log_probs[:, -1])
    last_probs = np.exp(last_log_probs)
    win_probs = last_probs @ bucket_values
    return sorted_moves[int(np.argmax(win_probs))]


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
    def fwd(params, tokens):
        return hk_model.apply(params, None, tokens, return_activations=False)

    _, bucket_values = utils.get_uniform_buckets_edges_values(num_buckets=128)
    bucket_values = np.array(bucket_values, dtype=np.float32)

    pairs_df = pd.read_parquet(PAIRS_PATH)
    test_end = min(TEST_START + N_TEST_POSITIONS, len(pairs_df))
    n = test_end - TEST_START

    n_processed = 0
    n_same_move = 0
    n_diff_move = 0
    n_skipped = 0
    examples = []

    print(f"\nComputing base-rate move-difference between fen_pin and fen_no_pin")
    print(f"on {n} test positions (no patching)...")

    t0 = time.time()
    for i, idx in enumerate(range(TEST_START, test_end)):
        row = pairs_df.iloc[idx]
        try:
            board_pin = chess.Board(row['fen_pin'])
            board_nopin = chess.Board(row['fen_no_pin'])
        except Exception:
            n_skipped += 1
            continue

        if board_pin.turn != board_nopin.turn:
            # Different sides to move; can't directly compare moves
            n_skipped += 1
            continue

        try:
            move_pin = get_recommended_move(board_pin, params, fwd, bucket_values)
            move_nopin = get_recommended_move(board_nopin, params, fwd, bucket_values)
        except Exception as e:
            n_skipped += 1
            continue

        if move_pin is None or move_nopin is None:
            n_skipped += 1
            continue

        n_processed += 1
        if move_pin.uci() == move_nopin.uci():
            n_same_move += 1
        else:
            n_diff_move += 1
            if len(examples) < 5:
                examples.append({
                    'idx': int(idx),
                    'fen_pin': row['fen_pin'],
                    'fen_no_pin': row['fen_no_pin'],
                    'move_pin': move_pin.uci(),
                    'move_no_pin': move_nopin.uci(),
                })

        done = i + 1
        if done % 50 == 0 or done == n:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (n - done) / rate if rate > 0 else 0
            current_rate = n_diff_move / max(n_processed, 1)
            print(f"  [{done:>4}/{n}] {rate:.1f} pos/sec, ETA {eta:.0f}s, "
                  f"current diff rate: {current_rate:.4f}")

    rate = n_diff_move / max(n_processed, 1)
    print(f"\n{'='*70}")
    print(f"BASE-RATE DIAGNOSTIC (no patching)")
    print(f"{'='*70}")
    print(f"  Positions processed: {n_processed} / {n}")
    print(f"  Skipped: {n_skipped}")
    print(f"  Same recommended move (pin == no_pin): {n_same_move}")
    print(f"  Different recommended move:           {n_diff_move} ({rate:.4f})")
    print()
    if examples:
        print("Examples of natural move difference:")
        for ex in examples:
            print(f"  idx={ex['idx']}: pin={ex['move_pin']} vs no_pin={ex['move_no_pin']}")
    print()
    print("Compare to per-action result: 2.8% recommended-move change after pin patching.")
    print(f"Patching recovers {0.028 / max(rate, 1e-6):.2%} of the natural rate "
          f"between paired positions.")

    out = {
        'model': MODEL_SIZE,
        'n_processed': n_processed,
        'n_skipped': n_skipped,
        'n_same_move': n_same_move,
        'n_different_move': n_diff_move,
        'natural_move_diff_rate': float(rate),
        'patching_move_change_rate_for_comparison': 0.028,
        'examples': examples,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
