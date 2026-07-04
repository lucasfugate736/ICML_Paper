"""Bootstrap of Delta_h_line for the placebo-concept control.

The current placebo result reports a single point estimate
(line-attack direction at matched norm produces 0.632 flip rate vs.
pin's 0.368). To estimate uncertainty in this number, we bootstrap
the line-attack direction:

  1. Reconstruct the 250 line-attack training pairs (same procedure
     as placebo_concept_v2.py).
  2. For B bootstrap iterations:
     a. Sample 200 pairs with replacement.
     b. Compute Delta_h_line^(b) at layer 6.
     c. Rescale to ||Delta_h_pin||.
     d. Apply on the 500 pin-paired test positions; measure flip rate.
  3. Report mean +/- std over B iterations for:
     - ||Delta_h_line^(b)||
     - cos(Delta_h_line^(b), Delta_h_pin)
     - flip rate at matched norm

We cache clean activations on the 500 test positions once at the
start, so each bootstrap iteration only requires patched forwards,
not clean+patched.

Adapted from placebo_concept_v2.py.
"""

import functools
import json
import sys
import time
import warnings
from collections import defaultdict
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
from chess_pin.checkpoint_loader import load_parameters

warnings.filterwarnings('ignore', category=FutureWarning)

# ---- Config ----
MODEL_SIZE = '270M'
CHECKPOINT_DIR = Path('/workspace/searchless_chess/checkpoints/270M')
NUM_LAYERS = 16
EMBEDDING_DIM = 1024

LAYER = 6
N_LINE_TRAIN_PAIRS = 200
N_LINE_PIN_TEST = 500
N_BOOTSTRAP = 50
SEED = 42

POSITIONS_PATH = Path('/workspace/chess-pin-interp/data/positions_balanced.parquet')
PIN_PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
LINE_LABELS_CACHE = Path('/workspace/chess-pin-interp/data/line_attack_labels_v2.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/placebo_bootstrap_B50.json')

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


# ---- Line-attack labeling (same as placebo_concept_v2.py) ----
def has_line_attack(fen):
    try:
        board = chess.Board(fen)
    except Exception:
        return False
    for king_color in (chess.WHITE, chess.BLACK):
        king_sq = board.king(king_color)
        if king_sq is None:
            continue
        king_rank = chess.square_rank(king_sq)
        king_file = chess.square_file(king_sq)
        enemy_color = not king_color
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is None or piece.color != enemy_color:
                continue
            if piece.piece_type not in (chess.ROOK, chess.BISHOP, chess.QUEEN):
                continue
            sq_rank = chess.square_rank(sq)
            sq_file = chess.square_file(sq)
            on_same_rank = (sq_rank == king_rank)
            on_same_file = (sq_file == king_file)
            on_same_diagonal = (
                abs(sq_rank - king_rank) == abs(sq_file - king_file)
            )
            if piece.piece_type == chess.ROOK:
                if on_same_rank or on_same_file:
                    return True
            elif piece.piece_type == chess.BISHOP:
                if on_same_diagonal:
                    return True
            elif piece.piece_type == chess.QUEEN:
                if on_same_rank or on_same_file or on_same_diagonal:
                    return True
    return False


def construct_line_attack_pairs(labeled_df, n_pairs):
    """Build pairs of (fen_with_line, fen_no_line) from same games. Same
    procedure as placebo_concept_v2.py - deterministic with seed=42."""
    by_game = defaultdict(list)
    for idx, row in labeled_df.iterrows():
        by_game[row['game_id']].append({
            'fen': row['fen'],
            'has_line_attack': row['has_line_attack'],
            'move_number': row['move_number'],
        })
    pairs = []
    rng = np.random.default_rng(42)
    game_ids = list(by_game.keys())
    rng.shuffle(game_ids)
    for game_id in game_ids:
        positions = by_game[game_id]
        with_line = [p for p in positions if p['has_line_attack']]
        without_line = [p for p in positions if not p['has_line_attack']]
        if not with_line or not without_line:
            continue
        with_line.sort(key=lambda p: p['move_number'])
        without_line.sort(key=lambda p: p['move_number'])
        best = None
        for w in with_line:
            for n in without_line:
                gap = abs(w['move_number'] - n['move_number'])
                if best is None or gap < best[0]:
                    best = (gap, w, n)
        if best is not None:
            pairs.append((best[1]['fen'], best[2]['fen']))
        if len(pairs) >= n_pairs:
            break
    return pairs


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

    # ---- Phase 1: Reconstruct line-attack pairs (use cached labels) ----
    print(f"\nPhase 1: Loading cached line-attack labels and rebuilding pairs...")
    if not LINE_LABELS_CACHE.exists():
        print(f"  Cache not found at {LINE_LABELS_CACHE}; "
              f"please run placebo_concept_v2.py first to generate it.")
        return
    labeled_df = pd.read_parquet(LINE_LABELS_CACHE)
    print(f"  Loaded {len(labeled_df)} positions.")

    line_pairs = construct_line_attack_pairs(
        labeled_df, n_pairs=N_LINE_TRAIN_PAIRS + 50
    )
    print(f"  Built {len(line_pairs)} line-attack pairs.")
    if len(line_pairs) < N_LINE_TRAIN_PAIRS:
        print(f"  ERROR: not enough pairs.")
        return

    # ---- Phase 2: Cache activations for all 250 line pairs at layer 6 ----
    print(f"\nPhase 2: Caching activations at layer {LAYER} for "
          f"{len(line_pairs)} line pairs...")
    t0 = time.time()
    sample = jnp.array(tok(line_pairs[0][0])[None, :])
    _ = forward_clean(params, sample)

    line_acts = []      # activation for fen with line-attack
    noline_acts = []    # activation for fen without line-attack
    for idx, (fen_line, fen_no_line) in enumerate(line_pairs):
        _, ap = forward_clean(params, jnp.array(tok(fen_line)[None, :]))
        _, an = forward_clean(params, jnp.array(tok(fen_no_line)[None, :]))
        line_acts.append(np.array(ap[LAYER][0]))
        noline_acts.append(np.array(an[LAYER][0]))
        if (idx + 1) % 50 == 0:
            print(f"  {idx+1}/{len(line_pairs)} in {time.time()-t0:.0f}s")
    line_acts = np.stack(line_acts)      # (n_pairs, 79, D)
    noline_acts = np.stack(noline_acts)
    print(f"  Cached. Shape: {line_acts.shape}")

    # ---- Phase 3: Compute Delta_h_pin for norm matching and cosine ----
    print(f"\nPhase 3: Computing Delta_h_pin at layer {LAYER}...")
    pin_pairs_df = pd.read_parquet(PIN_PAIRS_PATH)
    pin_acts, nopin_acts = [], []
    for idx in range(200):
        row = pin_pairs_df.iloc[idx]
        _, ap = forward_clean(params, jnp.array(tok(row['fen_pin'])[None, :]))
        _, an = forward_clean(params, jnp.array(tok(row['fen_no_pin'])[None, :]))
        pin_acts.append(np.array(ap[LAYER][0]))
        nopin_acts.append(np.array(an[LAYER][0]))
    delta_pin = np.mean(nopin_acts, axis=0) - np.mean(pin_acts, axis=0)
    norm_pin = float(np.linalg.norm(delta_pin))
    print(f"  ||Delta_pin|| = {norm_pin:.2f}")

    # ---- Phase 4: Cache clean activations for the 500 test positions ----
    print(f"\nPhase 4: Caching clean activations for "
          f"{N_LINE_PIN_TEST} test positions...")
    test_start = 200
    test_end = min(test_start + N_LINE_PIN_TEST, len(pin_pairs_df))
    actual_test = test_end - test_start

    test_tokens_list = []
    test_clean_acts_list = []   # acts at LAYER for each test position
    test_clean_argmaxes = []    # to compare against patched argmax

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pin_pairs_df.iloc[idx]
        toks = jnp.array(tok(row['fen_pin'])[None, :])
        lp_clean, acts_clean = forward_clean(params, toks)
        test_tokens_list.append(toks)
        test_clean_acts_list.append(acts_clean[LAYER])  # keep as jax array
        test_clean_argmaxes.append(int(np.argmax(np.array(lp_clean[0, -1]))))
        done = i + 1
        if done % 100 == 0 or done == actual_test:
            print(f"  [{done}/{actual_test}] in {time.time()-t0:.0f}s")
    print(f"  Cached.")

    # ---- Phase 5: Bootstrap loop ----
    print(f"\nPhase 5: Bootstrap with B={N_BOOTSTRAP} resamples of "
          f"{N_LINE_TRAIN_PAIRS} pairs each...")
    bootstrap_results = []
    rng = np.random.default_rng(SEED)

    for b in range(N_BOOTSTRAP):
        t_b = time.time()
        # Resample with replacement
        sample_indices = rng.choice(
            len(line_pairs), size=N_LINE_TRAIN_PAIRS, replace=True
        )
        # Compute delta_line for this resample
        line_mean = np.mean(line_acts[sample_indices], axis=0)
        noline_mean = np.mean(noline_acts[sample_indices], axis=0)
        delta_line = noline_mean - line_mean
        norm_line = float(np.linalg.norm(delta_line))
        cos_sim = float(np.sum(delta_line * delta_pin) /
                        (norm_line * norm_pin))
        # Rescale to ||delta_pin||
        delta_line_matched = delta_line * (norm_pin / norm_line)
        delta_jnp = jnp.array(delta_line_matched[None, :, :])

        # Apply on test positions
        flips = 0
        for i in range(actual_test):
            patched_acts = test_clean_acts_list[i] + delta_jnp
            lp_p = forward_patched(
                params, test_tokens_list[i], LAYER, patched_acts
            )
            patched_argmax = int(np.argmax(np.array(lp_p[0, -1])))
            if patched_argmax != test_clean_argmaxes[i]:
                flips += 1
        flip_rate = flips / actual_test

        bootstrap_results.append({
            'iter': b,
            'norm_line': norm_line,
            'cosine': cos_sim,
            'flip_rate': flip_rate,
            'flips': flips,
        })
        print(f"  [{b+1}/{N_BOOTSTRAP}] norm={norm_line:.1f}, "
              f"cos={cos_sim:.4f}, flip_rate={flip_rate:.4f} "
              f"({flips}/{actual_test}), took {time.time()-t_b:.0f}s")

    # ---- Summary ----
    norms = [r['norm_line'] for r in bootstrap_results]
    cosines = [r['cosine'] for r in bootstrap_results]
    flip_rates = [r['flip_rate'] for r in bootstrap_results]

    print(f"\n{'='*70}")
    print(f"BOOTSTRAP OF DELTA_H_LINE (B={N_BOOTSTRAP}, n=200 each)")
    print(f"{'='*70}")
    print(f"  Norm:      mean = {np.mean(norms):.2f}, "
          f"std = {np.std(norms):.2f}, "
          f"range = [{min(norms):.2f}, {max(norms):.2f}]")
    print(f"  Cosine:    mean = {np.mean(cosines):.4f}, "
          f"std = {np.std(cosines):.4f}, "
          f"range = [{min(cosines):.4f}, {max(cosines):.4f}]")
    print(f"  Flip rate: mean = {np.mean(flip_rates):.4f}, "
          f"std = {np.std(flip_rates):.4f}, "
          f"range = [{min(flip_rates):.4f}, {max(flip_rates):.4f}]")
    print()
    print(f"Original single-sample point estimates:")
    print(f"  Norm = 1444.13, cosine = 0.0622, flip rate (rescaled) = 0.6320")
    print(f"  Pin baseline flip rate (for reference) = 0.368")

    out = {
        'model': MODEL_SIZE,
        'layer': LAYER,
        'n_bootstrap': N_BOOTSTRAP,
        'n_pairs_per_resample': N_LINE_TRAIN_PAIRS,
        'n_test_positions': actual_test,
        'norm_pin': norm_pin,
        'norm_line_mean': float(np.mean(norms)),
        'norm_line_std': float(np.std(norms)),
        'cosine_mean': float(np.mean(cosines)),
        'cosine_std': float(np.std(cosines)),
        'flip_rate_mean': float(np.mean(flip_rates)),
        'flip_rate_std': float(np.std(flip_rates)),
        'flip_rate_min': float(min(flip_rates)),
        'flip_rate_max': float(max(flip_rates)),
        'iterations': bootstrap_results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
