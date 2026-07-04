# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implements a transformer model with optional activation read/patch hooks.

Patched version: adds (a) `return_activations` to expose the residual
stream after each transformer block, and (b) `patch_layer` /
`patch_activations` to overwrite the residual stream at a specific layer.
"""

from collections.abc import Sequence
import dataclasses
import enum
import functools
from typing import Any

import haiku as hk
import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np

from searchless_chess.src import constants


class PositionalEncodings(enum.Enum):
  SINUSOID = enum.auto()
  LEARNED = enum.auto()


@dataclasses.dataclass(kw_only=True)
class TransformerConfig:
  """Hyperparameters used in the Transformer architectures."""

  # The random seed for parameter initialization.
  seed: int = 1
  # The input vocabulary size.
  vocab_size: int
  # The output size (by default equal to the vocabulary size).
  output_size: int | None = None
  # The dimension of the first embedding.
  embedding_dim: int = 64
  # The number of multi-head attention layers.
  num_layers: int = 4
  # The number of heads per layer.
  num_heads: int = 8
  # Whether to use a causal mask or not.
  use_causal_mask: bool = True
  # The parameter initialization scale for the embeddings.
  emb_init_scale: float = 0.02
  # The positional encoding used with default sinusoidal.
  pos_encodings: PositionalEncodings = PositionalEncodings.SINUSOID
  # The maximum size of the context (used by the posional encodings).
  max_sequence_length: int | None = None
  # How much larger the hidden layer of the feedforward network should be
  # compared to the `embedding_dim`.
  widening_factor: int = 4
  # Whether to apply QK normalization trick in attention layer.
  apply_qk_layernorm: bool = False
  # Whether to apply post LN after final block.
  apply_post_ln: bool = True


def shift_right(targets: jax.Array) -> jax.Array:
  """Right-shift the one-hot encoded input by padding on the temporal axis."""
  bos_array = jnp.zeros((targets.shape[0], 1), dtype=jnp.uint8)
  padded_targets = jnp.concatenate([bos_array, targets], axis=1)
  return padded_targets[:, :-1]


def embed_sequences(
    sequences: jax.Array,
    config: TransformerConfig,
) -> jax.Array:
  """Returns embeddings for sequences of tokens, shape [B, T, V]."""
  embs_init = hk.initializers.TruncatedNormal(stddev=config.emb_init_scale)
  embeddings_layer = hk.Embed(
      vocab_size=config.vocab_size,
      embed_dim=config.embedding_dim,
      lookup_style=hk.EmbedLookupStyle.ARRAY_INDEX,
      w_init=embs_init,
  )
  embeddings = embeddings_layer(sequences).astype(jnp.float32)
  embeddings *= jnp.sqrt(config.embedding_dim).astype(jnp.float32)

  _, sequence_length, embedding_size = embeddings.shape

  match config.pos_encodings:
    case PositionalEncodings.SINUSOID:
      pos_encodings = sinusoid_position_encoding(
          sequence_length=sequence_length,
          hidden_size=embedding_size,
      )
    case PositionalEncodings.LEARNED:
      positions = jnp.arange(sequence_length)
      pos_encodings = hk.Embed(
          vocab_size=config.max_sequence_length,
          embed_dim=embedding_size,
      )(positions)
    case _:
      raise ValueError(f'Unknown positional encoding: {config.pos_encodings}')

  return embeddings + pos_encodings


def sinusoid_position_encoding(
    sequence_length: int,
    hidden_size: int,
    max_timescale: float = 1e4,
) -> np.ndarray:
  """Creates sinusoidal encodings of shape [sequence_length, hidden_size]."""
  freqs = np.arange(0, hidden_size, 2)
  inv_freq = max_timescale ** (-freqs / hidden_size)
  pos_seq = np.arange(start=0, stop=sequence_length)
  sinusoid_inp = np.einsum('i,j->ij', pos_seq, inv_freq)
  return np.concatenate(
      [np.sin(sinusoid_inp), np.cos(sinusoid_inp)], axis=-1
  )


def layer_norm(x: jax.Array) -> jax.Array:
  return hk.LayerNorm(axis=-1, create_scale=True, create_offset=True)(x)


class MultiHeadDotProductAttention(hk.Module):
  """Multi-head dot-product attention (Vaswani et al., 2017)."""

  def __init__(
      self,
      num_heads: int,
      num_hiddens_per_head: int,
      name: str | None = None,
      apply_qk_layernorm: bool = False,
  ):
    super().__init__(name=name)
    self._num_heads = num_heads
    self._num_hiddens_per_head = num_hiddens_per_head
    self._apply_qk_layernorm = apply_qk_layernorm

  def __call__(
      self,
      inputs_q: jax.Array,
      inputs_kv: jax.Array,
      mask: jax.Array | None = None,
  ) -> jax.Array:
    """Returns the output of the multi-head attention."""
    batch_size, sequence_length, embedding_size = inputs_q.shape
    num_hiddens = self._num_hiddens_per_head * self._num_heads

    q = hk.Linear(num_hiddens, with_bias=False)(inputs_q)
    k = hk.Linear(num_hiddens, with_bias=False)(inputs_kv)
    v = hk.Linear(num_hiddens, with_bias=False)(inputs_kv)

    if self._apply_qk_layernorm:
      q = layer_norm(q)
      k = layer_norm(k)

    new_shape = (batch_size, -1, self._num_heads, self._num_hiddens_per_head)
    q = q.reshape(new_shape)
    k = k.reshape(new_shape)
    v = v.reshape(new_shape)

    attention = jnp.einsum('bthd,bThd->bhtT', q, k)
    attention *= 1.0 / jnp.sqrt(self._num_hiddens_per_head)

    if mask is not None:
      attention = jnp.where(mask, attention, jnp.finfo(jnp.float32).min)

    normalized_attention = jnn.softmax(attention)
    output = jnp.einsum('bhtT,bThd->bthd', normalized_attention, v)
    output = output.reshape((batch_size, sequence_length, num_hiddens))
    return hk.Linear(embedding_size, with_bias=False)(output)


def _mlp_block(inputs: jax.Array, config: TransformerConfig) -> jax.Array:
  """Gated MLP block for the Transformer."""
  ffn_dim = config.embedding_dim * config.widening_factor
  split_1 = hk.Linear(ffn_dim, with_bias=False)(inputs)
  split_2 = hk.Linear(ffn_dim, with_bias=False)(inputs)
  gate_output = jnn.silu(split_1) * split_2
  return hk.Linear(config.embedding_dim, with_bias=False)(gate_output)


def _attention_block(inputs: jax.Array, config: TransformerConfig) -> jax.Array:
  """Attention block for the Transformer."""
  batch_size, sequence_length = inputs.shape[:2]
  if config.use_causal_mask:
    causal_mask = np.tril(
        np.ones((batch_size, 1, sequence_length, sequence_length))
    )
  else:
    causal_mask = None
  block = MultiHeadDotProductAttention(
      num_heads=config.num_heads,
      num_hiddens_per_head=config.embedding_dim // config.num_heads,
      apply_qk_layernorm=config.apply_qk_layernorm,
  )
  return block(inputs_q=inputs, inputs_kv=inputs, mask=causal_mask)


def transformer_decoder(
    targets: jax.Array,
    config: TransformerConfig,
    return_activations: bool = False,
    patch_layer: int | None = None,
    patch_activations: jax.Array | None = None,
) -> jax.Array:
  """Returns the transformer decoder output, shape [B, T, V].

  Follows the LLaMa architecture:
  https://github.com/facebookresearch/llama/blob/main/llama/model.py

  Patched version: supports reading and overwriting the residual stream.

  Args:
    targets: The integer target values, shape [B, T].
    config: The config to use for the transformer.
    return_activations: If True, also return the residual stream after each
      transformer block (list of length num_layers + 1; index 0 is the post-
      embedding residual; index L is the residual after block L).
    patch_layer: If not None, overwrite the residual stream at this layer
      with `patch_activations`. Layer index follows the same convention as
      `return_activations`: 0 = post-embedding, L = output of block L.
    patch_activations: The activations to overwrite with, shape [B, T, D].
  """
  # Right shift the targets to get the inputs (the first token is now a 0).
  inputs = shift_right(targets)

  # Embeds the inputs and adds positional encodings.
  embeddings = embed_sequences(inputs, config)

  h = embeddings

  # Apply patching at layer 0 (post-embedding) if requested.
  if patch_layer == 0 and patch_activations is not None:
    h = patch_activations

  activations = [h] if return_activations else None

  for layer_idx in range(config.num_layers):
    attention_input = layer_norm(h)
    attention = _attention_block(attention_input, config)
    h += attention
    mlp_input = layer_norm(h)
    mlp_output = _mlp_block(mlp_input, config)
    h += mlp_output

    # Apply patching at this layer's output if requested.
    # layer_idx + 1 is the index after the L-th block (so layer 1 = after
    # block 0, etc.) — matches the indexing of `activations` below.
    if patch_layer == (layer_idx + 1) and patch_activations is not None:
      h = patch_activations

    if return_activations:
      activations.append(h)

  if config.apply_post_ln:
    h = layer_norm(h)
  logits = hk.Linear(config.output_size)(h)
  log_probs = jnn.log_softmax(logits, axis=-1)

  if return_activations:
    return log_probs, activations
  return log_probs


def build_transformer_predictor(
    config: TransformerConfig,
) -> constants.Predictor:
  """Returns a transformer predictor."""
  model = hk.transform(functools.partial(transformer_decoder, config=config))
  return constants.Predictor(initial_params=model.init, predict=model.apply)
