"""Placebo concept control v2: line-attack direction at layer 6.

Corrections from v1:
  1. has_line_attack now checks BOTH sides (matches the convention of
     positions_balanced.parquet's has_pin and paired_positions.parquet,
     where pin labels are not restricted to side-to-move).
  2. We also test a NORM-MATCHED line direction: rescaling
     Delta_h_line to ||Delta_h_pin||, which lets us cleanly disambiguate
     direction-vs-magnitude as we did for cross-layer patching.

The experiment:
  - Compute Delta_h_line at layer 6 from line-attack-paired training data
  - Compute Delta_h_pin at layer 6 from pin-paired training data
  - Patch with three directions on the same 500 pin-paired held-out
    positions:
      (a) Delta_h_pin (native norm)        — sanity check ~0.368
      (b) Delta_h_line (native norm)
      (c) Delta_h_line rescaled to ||Delta_h_pin|| (norm-matched)
  - Report flip rates, KL, logit diffs, and cosine similarity.

Adapted from placebo_concept.py (v1).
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

POSITIONS_PATH = Path('/workspace/chess-pin-interp/data/positions_balanced.parquet')
PIN_PAIRS_PATH = Path('/workspace/chess-pin-interp/data/paired_positions.parquet')
OUT_PATH = Path('/workspace/chess-pin-interp/results/placebo_concept_v2.json')
LINE_LABELS_CACHE = Path('/workspace/chess-pin-interp/data/line_attack_labels_v2.parquet')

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


# ---- Line-attack labeling (BOTH sides — matches has_pin convention) ----
def has_line_attack(fen):
    """Returns True iff EITHER side's king shares a rank/file/diagonal
    with at least one enemy slider (R/B/Q on appropriate line),
    regardless of intervening pieces. Strict superset of any-color pin.
    """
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


def label_line_attack_dataset(positions_df):
    """Adds has_line_attack column to positions_df. Caches result."""
    if LINE_LABELS_CACHE.exists():
        print(f"  Loading cached line-attack labels from {LINE_LABELS_CACHE}")
        cached = pd.read_parquet(LINE_LABELS_CACHE)
        return cached

    print(f"  Labeling line-attack on {len(positions_df)} positions "
          f"(either-side convention)...")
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
    """Build pairs of (fen_with_line, fen_no_line) from the same game."""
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

    print(f"  Built {len(pairs)} pairs.")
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

    # ---- Phase 1a: Label line-attack ----
    print("\nPhase 1a: Labeling line-attack on positions_balanced.parquet "
          "(either-side convention)...")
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

    if pin_implies_line < 0.95:
        print(f"  WARNING: P(line|pin) is below 0.95; labeler may still have a bug.")

    # ---- Phase 1b: Build line-attack pairs ----
    print(f"\nPhase 1b: Building line-attack pairs...")
    line_pairs = construct_line_attack_pairs(
        labeled_df, n_pairs=N_LINE_TRAIN_PAIRS + 50
    )
    n_train_use = min(N_LINE_TRAIN_PAIRS, len(line_pairs))

    # ---- Phase 2: Compute Delta_h_line at layer 6 ----
    print(f"\nPhase 2: Computing Delta_h_line at layer {LAYER} from "
          f"{n_train_use} pairs...")
    t0 = time.time()
    line_acts, noline_acts = [], []
    sample = jnp.array(tok(line_pairs[0][0])[None, :])
    _ = forward_clean(params, sample)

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

    # ---- Phase 3: Compute Delta_h_pin at layer 6 ----
    print(f"\nPhase 3: Computing Delta_h_pin at layer {LAYER} from 200 pairs...")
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

    cos_sim = float(np.sum(delta_line * delta_pin) / (norm_line * norm_pin))
    print(f"  ||Delta_pin||_2 = {norm_pin:.2f}")
    print(f"  cos(Delta_line, Delta_pin) = {cos_sim:.4f}")

    # Norm-matched line direction (scaled to pin's norm)
    delta_line_matched = delta_line * (norm_pin / norm_line)
    print(f"  Norm-matched Delta_line: rescaled from {norm_line:.2f} "
          f"to {np.linalg.norm(delta_line_matched):.2f}")

    # ---- Phase 4: Patch with all three directions on 500 pin test pairs ----
    print(f"\nPhase 4: Patching with three directions on 500 pin-paired "
          f"test positions...")
    test_start = 200
    test_end = min(test_start + N_LINE_PIN_TEST, len(pin_pairs_df))
    actual_test = test_end - test_start

    # Compile patched
    sample = jnp.array(tok(pin_pairs_df.iloc[test_start]['fen_pin'])[None, :])
    _, sample_acts = forward_clean(params, sample)
    sample_patched = sample_acts[LAYER] + jnp.array(delta_pin[None, :, :])
    _ = forward_patched(params, sample, LAYER, sample_patched)

    conditions = [
        ('Δh_pin (native)', delta_pin),
        ('Δh_line (native)', delta_line),
        ('Δh_line (rescaled to ||Δh_pin||)', delta_line_matched),
    ]
    results = {label: {'flips': 0, 'kls': [], 'ldiffs': []}
               for (label, _) in conditions}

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

        for (label, d) in conditions:
            patched_acts = acts_clean[LAYER] + jnp.array(d[None, :, :])
            lp_patched = forward_patched(params, tokens, LAYER, patched_acts)
            patched_logits = np.array(lp_patched[0, -1])
            patched_argmax = int(np.argmax(patched_logits))
            patched_logprobs = patched_logits - np.logaddexp.reduce(patched_logits)
            kl = float(np.sum(clean_probs * (clean_logprobs - patched_logprobs)))
            ldiff = float(patched_logits[clean_argmax] - clean_top_logit)
            if patched_argmax != clean_argmax:
                results[label]['flips'] += 1
            results[label]['kls'].append(kl)
            results[label]['ldiffs'].append(ldiff)

        done = i + 1
        if done % 100 == 0 or done == actual_test:
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (actual_test - done) / rate if rate > 0 else 0
            print(f"  [{done:>4}/{actual_test}] {rate:.1f} pairs/sec, "
                  f"ETA {eta:.0f}s")

    # ---- Summary ----
    print(f"\n{'='*72}")
    print(f"PLACEBO-CONCEPT EXPERIMENT v2 (270M, layer {LAYER}, N={actual_test})")
    print(f"{'='*72}")
    print(f"  ||Δh_line||: {norm_line:.2f}")
    print(f"  ||Δh_pin|| : {norm_pin:.2f}")
    print(f"  cos(Δh_line, Δh_pin): {cos_sim:.4f}")
    print(f"  Concept rates (in 38K): line={line_rate:.4f}, pin={pin_rate:.4f}")
    print(f"  P(line | pin): {pin_implies_line:.4f}")
    print()
    print(f"{'Direction':<40} | {'flip rate':>10} | {'mean KL':>10} | "
          f"{'logit diff':>11}")
    print('-' * 84)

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
        'conditions': [],
    }
    for (label, _) in conditions:
        flip = results[label]['flips'] / actual_test
        mkl = float(np.mean(results[label]['kls']))
        mld = float(np.mean(results[label]['ldiffs']))
        print(f"{label:<40} | {flip:>10.4f} | {mkl:>10.4f} | {mld:>+11.4f}")
        out['conditions'].append({
            'label': label,
            'flip_rate': float(flip),
            'mean_kl': mkl,
            'mean_logit_diff': mld,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {OUT_PATH}")
    print()
    print("Headline comparison: Δh_pin (native) vs.\\ Δh_line (rescaled to ||Δh_pin||):")
    pin_native = results['Δh_pin (native)']['flips'] / actual_test
    line_matched = results['Δh_line (rescaled to ||Δh_pin||)']['flips'] / actual_test
    print(f"  Pin: {pin_native:.4f}")
    print(f"  Line (norm-matched): {line_matched:.4f}")
    print(f"  Ratio (pin/line): {pin_native / max(line_matched, 1e-6):.2f}x")


if __name__ == '__main__':
    main()
