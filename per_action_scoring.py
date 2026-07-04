"""Per-action scoring loop with patching at layer 6.

For each test position, this measures whether the model's recommended
move changes when we patch with the pin direction at layer 6, using
the full action-value scoring pipeline from
searchless_chess.engines.neural_engines.ActionValueEngine.

For each position:
  1. Enumerate legal moves (sorted by UCI).
  2. Build a batch of n_moves sequences: tokenized_FEN + action_token + dummy.
  3. Forward-pass to get logits at the last position (shape (n_moves, 128)).
  4. Convert to win probabilities via inner product with bucket centers.
  5. argmax → recommended move (clean or patched).

We compare clean recommended move vs. patched recommended move on
the same 500 pin-paired test positions. The headline number is
"% positions where the recommended move changes".

This closes the most prominent acknowledged limitation in the paper:
the existing flip-rate metric is over return-value buckets for a
fixed (state, action) input; this experiment measures the
*move-recommendation* change instead.

Adapted from cross_layer_patching.py + ActionValueEngine.analyse.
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

# ---- Config ----
MODEL_SIZE = '270M'
CHECKPOINT_DIR = Path('/workspace/searchless_chess/checkpoints/270M')
NUM_LAYERS = 16
EMBEDDING_DIM = 1024
LAYER = 6
N_MEAN_PAIRS = 200
N_TEST_POSITIONS = 500   # subset of paired_positions to score

PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/per_action_scoring.json')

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
        sequences: int32 array of shape (n_moves, 79) — one sequence per legal move
        sorted_moves: list of chess.Move corresponding to each row
    """
    sorted_moves = eng.get_ordered_legal_moves(board)
    if len(sorted_moves) == 0:
        return None, []
    legal_actions = np.array(
        [utils.MOVE_TO_ACTION[m.uci()] for m in sorted_moves],
        dtype=np.int32,
    )[:, None]  # (n_moves, 1)

    tokenized_fen = tokenizer.tokenize(board.fen()).astype(np.int32)
    fen_batch = np.stack([tokenized_fen] * len(sorted_moves))  # (n_moves, 77)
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

    # Bucket centers for converting log-probs to expected return.
    # get_uniform_buckets_edges_values returns (edges, values).
    _, bucket_values = utils.get_uniform_buckets_edges_values(num_buckets=128)
    bucket_values = np.array(bucket_values, dtype=np.float32)
    print(f"  bucket_values: shape={bucket_values.shape}, "
          f"range=[{bucket_values.min():.3f}, {bucket_values.max():.3f}]")

    # JIT-compiled forward passes. We use static_argnames for patch_layer
    # so each value triggers its own compilation; we'll use only patch_layer=6.
    @jax.jit
    def forward_clean(params, tokens):
        return hk_model.apply(params, None, tokens, return_activations=True)

    @jax.jit
    def forward_clean_no_acts(params, tokens):
        return hk_model.apply(params, None, tokens, return_activations=False)

    @functools.partial(jax.jit, static_argnames=('patch_layer',))
    def forward_patched(params, tokens, patch_layer, patch_acts):
        return hk_model.apply(
            params, None, tokens, return_activations=False,
            patch_layer=patch_layer, patch_activations=patch_acts,
        )

    pairs_df = pd.read_parquet(PAIRS_PATH)

    # ---- Phase 1: Compute Δh_pin at layer 6 (single-row forward passes) ----
    print(f"\nPhase 1: Computing Delta_h_pin at layer {LAYER} from "
          f"{N_MEAN_PAIRS} pairs...")
    t0 = time.time()
    sample_tokens = jnp.array(
        np.concatenate([
            tokenizer.tokenize(pairs_df.iloc[0]['fen_pin']).astype(np.int32),
            np.zeros(2, dtype=np.int32),
        ])[None, :]
    )
    _ = forward_clean(params, sample_tokens)  # warm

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

    delta = np.mean(nopin_acts, axis=0) - np.mean(pin_acts, axis=0)
    norm_delta = float(np.linalg.norm(delta))
    print(f"  ||Delta||_2 = {norm_delta:.2f}, took {time.time()-t0:.1f}s")

    # ---- Phase 2: Per-action scoring on test positions ----
    test_start = N_MEAN_PAIRS
    test_end = min(test_start + N_TEST_POSITIONS, len(pairs_df))
    actual_test = test_end - test_start

    # Track results
    n_processed = 0
    n_clean_eq_patched = 0   # recommended move unchanged
    n_move_changed = 0       # recommended move changed
    n_skipped = 0            # positions with no legal moves or other issues
    examples = []            # first 5 positions where move changes

    # Compile per-batch-size lazily - JAX will recompile when n_moves changes.
    # We pre-warm with a typical size.
    sample_board = chess.Board(pairs_df.iloc[test_start]['fen_pin'])
    seqs_warm, _ = build_action_sequences(sample_board)
    if seqs_warm is not None:
        seqs_jnp = jnp.array(seqs_warm)
        _, acts_warm = forward_clean(params, seqs_jnp)
        # Patched warm
        broadcast_delta = jnp.broadcast_to(
            jnp.array(delta[None, :, :]), acts_warm[LAYER].shape
        )
        patched = acts_warm[LAYER] + broadcast_delta
        _ = forward_patched(params, seqs_jnp, LAYER, patched)
        print(f"  Warmed JIT for n_moves={seqs_warm.shape[0]}")

    print(f"\nPhase 2: Scoring {actual_test} positions per-action...")
    print(f"  For each position, runs 1 batched clean forward + 1 batched patched forward")

    t0 = time.time()
    last_recompile_size = -1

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

        n_moves = sequences_np.shape[0]
        sequences = jnp.array(sequences_np)

        # CLEAN: forward with return_activations=True (we need acts for patching)
        log_probs_clean, acts_clean = forward_clean(params, sequences)
        # log_probs_clean shape: (n_moves, 79, 128)
        # last-position: (n_moves, 128)
        last_log_probs_clean = np.array(log_probs_clean[:, -1])
        last_probs_clean = np.exp(last_log_probs_clean)
        win_probs_clean = last_probs_clean @ bucket_values  # (n_moves,)
        clean_best_idx = int(np.argmax(win_probs_clean))
        clean_best_move = sorted_moves[clean_best_idx]

        # PATCHED: replace acts at layer L with acts + delta (broadcast across batch)
        delta_jnp = jnp.array(delta[None, :, :])  # (1, 79, D)
        patched_acts = acts_clean[LAYER] + delta_jnp  # broadcasts to (n_moves, 79, D)

        log_probs_patched = forward_patched(
            params, sequences, LAYER, patched_acts
        )
        last_log_probs_patched = np.array(log_probs_patched[:, -1])
        last_probs_patched = np.exp(last_log_probs_patched)
        win_probs_patched = last_probs_patched @ bucket_values
        patched_best_idx = int(np.argmax(win_probs_patched))
        patched_best_move = sorted_moves[patched_best_idx]

        n_processed += 1
        if clean_best_idx == patched_best_idx:
            n_clean_eq_patched += 1
        else:
            n_move_changed += 1
            if len(examples) < 5:
                examples.append({
                    'idx': int(idx),
                    'fen': row['fen_pin'],
                    'n_legal_moves': int(n_moves),
                    'clean_recommended': clean_best_move.uci(),
                    'patched_recommended': patched_best_move.uci(),
                    'clean_win_prob': float(win_probs_clean[clean_best_idx]),
                    'patched_win_prob': float(win_probs_patched[patched_best_idx]),
                })

        done = i + 1
        if done % 25 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            move_change_rate = n_move_changed / max(n_processed, 1)
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pos/sec, "
                  f"ETA {eta:.0f}s, "
                  f"current move-change rate: {move_change_rate:.4f}")

    move_change_rate = n_move_changed / max(n_processed, 1)
    print(f"\n{'='*70}")
    print(f"PER-ACTION SCORING RESULTS (270M, layer {LAYER})")
    print(f"{'='*70}")
    print(f"  Positions processed:  {n_processed} / {actual_test}")
    print(f"  Positions skipped:    {n_skipped}")
    print(f"  Recommended move unchanged: {n_clean_eq_patched}")
    print(f"  Recommended move changed:   {n_move_changed} ({move_change_rate:.4f})")
    print()
    if examples:
        print("Example positions where the recommended move changed:")
        for ex in examples:
            print(f"  idx={ex['idx']}: clean={ex['clean_recommended']} "
                  f"(p={ex['clean_win_prob']:.4f}) -> "
                  f"patched={ex['patched_recommended']} "
                  f"(p={ex['patched_win_prob']:.4f}), {ex['n_legal_moves']} legal moves")
    print()
    print("Note: the existing 35.2% flip rate measures change in the model's")
    print("highest-probability return-value bucket for a fixed (state, action=0)")
    print("input, while THIS experiment measures change in the model's actual")
    print("recommended move (argmax over expected returns across all legal moves).")

    out = {
        'model': MODEL_SIZE,
        'layer': LAYER,
        'n_processed': n_processed,
        'n_skipped': n_skipped,
        'n_recommended_move_unchanged': n_clean_eq_patched,
        'n_recommended_move_changed': n_move_changed,
        'move_change_rate': float(move_change_rate),
        'delta_norm': norm_delta,
        'examples': examples,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
