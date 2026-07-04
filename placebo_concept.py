"""Placebo concept control: line-attack direction at layer 6.

Question: is the pin direction's behavioral effect specifically about
*pins* (king on same line as enemy slider, with one intervening piece
of the side-to-move), or is it actually about a more general
"king-on-line-with-enemy-slider" geometry that pin happens to be an
instance of?

To test, we construct a placebo concept: \"line-attack present\" =
the side-to-move's king is on the same rank, file, or diagonal as an
enemy slider (rook on rank/file, bishop on diagonal, queen on both),
*regardless* of intervening pieces. This is the strict superset of
the pin condition. If pin-direction patching's 35.2% effect is really
about line-attack geometry, then a line-attack direction should
produce comparable effects. If pin patching is genuinely
pin-specific, the line-attack direction should produce a much smaller
effect.

Pipeline:
  1. Label `has_line_attack` for all 38K positions in
     positions_balanced.parquet using python-chess.
  2. Construct paired line-attack samples (line-attack present in one
     of the pair, absent in the other) from the same game.
  3. Compute Delta_h_line at layer 6 from 200 train pairs.
  4. Patch with Delta_h_line on the same 500 pin-paired test set used
     for the main results, comparing flip rate to the pin-direction
     patching's 35.2%.
  5. Report flip rate, KL, logit diff, and cosine similarity between
     Delta_h_line and Delta_h_pin.

Adapted from cross_layer_patching.py.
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
N_LINE_PIN_TEST = 500   # number of pin-paired positions to evaluate on

POSITIONS_PATH = Path('/workspace/chess-pin-interp/data/positions_balanced.parquet')
PIN_PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/placebo_concept.json')
LINE_LABELS_CACHE = Path('/workspace/chess-pin-interp/data/line_attack_labels.parquet')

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


# ---- Line-attack labeling ----
def has_line_attack(fen):
    """Returns True iff the side-to-move's king shares a rank, file, or
    diagonal with at least one enemy slider (R/B/Q), regardless of
    intervening pieces. This is the strict superset of the pin condition.
    """
    try:
        board = chess.Board(fen)
    except Exception:
        return False

    stm = board.turn
    enemy = not stm

    king_sq = board.king(stm)
    if king_sq is None:
        return False

    king_rank = chess.square_rank(king_sq)
    king_file = chess.square_file(king_sq)

    enemy_sliders = []
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.color != enemy:
            continue
        if piece.piece_type in (chess.ROOK, chess.BISHOP, chess.QUEEN):
            enemy_sliders.append((sq, piece.piece_type))

    for sq, pt in enemy_sliders:
        sq_rank = chess.square_rank(sq)
        sq_file = chess.square_file(sq)
        on_same_rank = (sq_rank == king_rank)
        on_same_file = (sq_file == king_file)
        on_same_diagonal = (
            abs(sq_rank - king_rank) == abs(sq_file - king_file)
        )

        if pt == chess.ROOK:
            if on_same_rank or on_same_file:
                return True
        elif pt == chess.BISHOP:
            if on_same_diagonal:
                return True
        elif pt == chess.QUEEN:
            if on_same_rank or on_same_file or on_same_diagonal:
                return True

    return False


def label_line_attack_dataset(positions_df):
    """Adds has_line_attack column to positions_df. Caches result."""
    if LINE_LABELS_CACHE.exists():
        print(f"  Loading cached line-attack labels from {LINE_LABELS_CACHE}")
        cached = pd.read_parquet(LINE_LABELS_CACHE)
        return cached

    print(f"  Labeling line-attack on {len(positions_df)} positions...")
    t0 = time.time()
    labels = []
    for i, fen in enumerate(positions_df['fen']):
        labels.append(has_line_attack(fen))
        if (i + 1) % 5000 == 0:
            print(f"    {i+1}/{len(positions_df)} in {time.time()-t0:.0f}s")

    out = positions_df.copy()
    out['has_line_attack'] = labels
    LINE_LABELS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(LINE_LABELS_CACHE)
    print(f"  Done in {time.time()-t0:.0f}s. Saved to {LINE_LABELS_CACHE}")
    return out


def construct_line_attack_pairs(labeled_df, n_pairs):
    """Build pairs of (fen_with_line, fen_no_line) drawn from the same
    game, using the same 'pair_type=game_based' design as the pin pairs.

    Returns a list of (fen_line, fen_no_line) tuples.
    """
    print(f"  Constructing {n_pairs} line-attack pairs from same games...")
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
        # pick the with/without pair closest in move number to control
        # for game-state similarity
        with_line.sort(key=lambda p: p['move_number'])
        without_line.sort(key=lambda p: p['move_number'])

        # closest-pair search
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

    print(f"  Built {len(pairs)} pairs.")
    return pairs


def main():
    # ---- Load model ----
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

    # ---- Phase 1a: Label line-attack on the 38K positions ----
    print("\nPhase 1a: Labeling line-attack on positions_balanced.parquet...")
    positions_df = pd.read_parquet(POSITIONS_PATH)
    print(f"  Loaded {len(positions_df)} positions.")
    labeled_df = label_line_attack_dataset(positions_df)

    line_rate = float(labeled_df['has_line_attack'].mean())
    pin_rate = float(labeled_df['has_pin'].mean())
    pin_implies_line = float(
        labeled_df[labeled_df['has_pin']]['has_line_attack'].mean()
    )
    print(f"  has_line_attack rate: {line_rate:.4f}")
    print(f"  has_pin rate:         {pin_rate:.4f}")
    print(f"  P(line | pin): {pin_implies_line:.4f} (sanity: should be ~1.0)")

    # ---- Phase 1b: Build line-attack pairs ----
    print(f"\nPhase 1b: Building line-attack pairs (need {N_LINE_TRAIN_PAIRS}+ for training)...")
    line_pairs = construct_line_attack_pairs(
        labeled_df, n_pairs=N_LINE_TRAIN_PAIRS + 50
    )
    if len(line_pairs) < N_LINE_TRAIN_PAIRS:
        print(f"  WARNING: only got {len(line_pairs)} pairs, "
              f"requested {N_LINE_TRAIN_PAIRS}")
    n_train_use = min(N_LINE_TRAIN_PAIRS, len(line_pairs))

    # ---- Phase 2: Compute Delta_h_line at layer 6 ----
    print(f"\nPhase 2: Computing Delta_h_line at layer {LAYER} from "
          f"{n_train_use} pairs...")
    t0 = time.time()
    line_acts, noline_acts = [], []
    sample = jnp.array(tok(line_pairs[0][0])[None, :])
    _ = forward_clean(params, sample)  # warm JIT

    for idx in range(n_train_use):
        fen_line, fen_no_line = line_pairs[idx]
        _, ap = forward_clean(params, jnp.array(tok(fen_line)[None, :]))
        _, an = forward_clean(params, jnp.array(tok(fen_no_line)[None, :]))
        line_acts.append(np.array(ap[LAYER][0]))
        noline_acts.append(np.array(an[LAYER][0]))

    delta_line = np.mean(noline_acts, axis=0) - np.mean(line_acts, axis=0)
    norm_line = float(np.linalg.norm(delta_line))
    print(f"  ||Delta_line||_2 = {norm_line:.2f}, "
          f"took {time.time()-t0:.1f}s")

    # ---- Phase 3: Compute Delta_h_pin at layer 6 (for direct comparison) ----
    print(f"\nPhase 3: Computing Delta_h_pin at layer {LAYER} from "
          f"200 pairs (for direct comparison)...")
    t0 = time.time()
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

    # Cosine similarity between delta_line and delta_pin
    cos_sim = float(np.sum(delta_line * delta_pin) / (norm_line * norm_pin))
    print(f"  ||Delta_pin||_2 = {norm_pin:.2f}")
    print(f"  cos(Delta_line, Delta_pin) = {cos_sim:.4f}")

    # ---- Phase 4: Patch with Delta_h_line on 500 pin-paired test positions ----
    print(f"\nPhase 4: Patching with Delta_line on 500 pin-paired test positions...")
    test_start = 200  # the same offset used by other scripts
    test_end = min(test_start + N_LINE_PIN_TEST, len(pin_pairs_df))
    actual_test = test_end - test_start

    # Compile patched
    sample = jnp.array(tok(pin_pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    sample_patched = sample_acts[LAYER] + jnp.array(delta_line[None, :, :])
    _ = forward_patched(params, sample, LAYER, sample_patched)

    line_flips = 0
    line_kls = []
    line_logit_diffs = []
    pin_flips = 0   # also reproduce the pin-direction baseline on the same set
    pin_kls = []
    pin_logit_diffs = []

    t0 = time.time()
    for i, idx in enumerate(range(test_start, test_end)):
        row = pin_pairs_df.iloc[idx]
        tokens = jnp.array(tok(row['fen_pin'])[None, :])

        lp_clean, acts_clean = forward_clean(params, tokens)
        clean_logits = np.array(lp_clean[0, -1])
        clean_argmax = int(np.argmax(clean_logits))
        clean_top_logit = float(clean_logits[clean_argmax])
        clean_logprobs = clean_logits - np.logaddexp.reduce(clean_logits)
        clean_probs = np.exp(clean_logprobs)

        # Line-direction patching
        patched_acts = acts_clean[LAYER] + jnp.array(delta_line[None, :, :])
        lp_patched = forward_patched(params, tokens, LAYER, patched_acts)
        patched_logits = np.array(lp_patched[0, -1])
        patched_argmax = int(np.argmax(patched_logits))
        patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
        kl = float(np.sum(clean_probs * (clean_logprobs - patched_logprobs)))
        ldiff = float(patched_logits[clean_argmax] - clean_top_logit)
        if patched_argmax != clean_argmax:
            line_flips += 1
        line_kls.append(kl)
        line_logit_diffs.append(ldiff)

        # Pin-direction patching (sanity check; should reproduce ~0.368)
        patched_acts_p = acts_clean[LAYER] + jnp.array(delta_pin[None, :, :])
        lp_patched_p = forward_patched(params, tokens, LAYER, patched_acts_p)
        patched_logits_p = np.array(lp_patched_p[0, -1])
        patched_argmax_p = int(np.argmax(patched_logits_p))
        patched_logprobs_p = patched_logits_p - np.logaddexp.reduce(patched_logits_p)
        kl_p = float(np.sum(clean_probs * (clean_logprobs - patched_logprobs_p)))
        ldiff_p = float(patched_logits_p[clean_argmax] - clean_top_logit)
        if patched_argmax_p != clean_argmax:
            pin_flips += 1
        pin_kls.append(kl_p)
        pin_logit_diffs.append(ldiff_p)

        done = i + 1
        if done % 100 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    line_flip_rate = line_flips / actual_test
    line_mean_kl = float(np.mean(line_kls))
    line_mean_ldiff = float(np.mean(line_logit_diffs))
    pin_flip_rate = pin_flips / actual_test
    pin_mean_kl = float(np.mean(pin_kls))
    pin_mean_ldiff = float(np.mean(pin_logit_diffs))

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"PLACEBO-CONCEPT EXPERIMENT (270M, layer {LAYER}, N={actual_test})")
    print(f"{'='*70}")
    print(f"  Δh_line  norm: {norm_line:.2f}")
    print(f"  Δh_pin   norm: {norm_pin:.2f}")
    print(f"  cos(Δh_line, Δh_pin): {cos_sim:.4f}")
    print()
    print(f"  Concept  base rate (in 38K): line={line_rate:.4f}, pin={pin_rate:.4f}")
    print(f"  P(line | pin): {pin_implies_line:.4f}")
    print()
    print(f"{'Direction':<12} | {'flip rate':>10} | {'mean KL':>10} | {'logit diff':>11}")
    print('-' * 55)
    print(f"{'Δh_line':<12} | {line_flip_rate:>10.4f} | "
          f"{line_mean_kl:>10.4f} | {line_mean_ldiff:>+11.4f}")
    print(f"{'Δh_pin':<12} | {pin_flip_rate:>10.4f} | "
          f"{pin_mean_kl:>10.4f} | {pin_mean_ldiff:>+11.4f}")
    print()
    print(f"Pin-vs-Line ratio: {pin_flip_rate / max(line_flip_rate, 1e-6):.2f}x")
    print()
    print("Interpretation:")
    print(f"  If line ≈ pin (~30-35%): pin direction is line-attack-geometry")
    print(f"  If line << pin (5-15%):  pin direction is pin-specific")
    print(f"  Mid-range (15-25%):      partial overlap; structure beyond")
    print(f"                           line-attack matters for some flips")

    out = {
        'model': MODEL_SIZE,
        'layer': LAYER,
        'n_test': actual_test,
        'norm_line': norm_line,
        'norm_pin': norm_pin,
        'cosine_similarity': cos_sim,
        'concept_rates': {
            'line': line_rate,
            'pin': pin_rate,
            'p_line_given_pin': pin_implies_line,
        },
        'line_direction': {
            'flip_rate': float(line_flip_rate),
            'mean_kl': line_mean_kl,
            'mean_logit_diff': line_mean_ldiff,
        },
        'pin_direction_baseline': {
            'flip_rate': float(pin_flip_rate),
            'mean_kl': pin_mean_kl,
            'mean_logit_diff': pin_mean_ldiff,
        },
        'pin_to_line_ratio': float(
            pin_flip_rate / max(line_flip_rate, 1e-6)
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")


if __name__ == '__main__':
    main()
