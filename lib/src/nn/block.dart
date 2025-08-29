// lib/src/nn/block.dart — Pre-LN Transformer block

import '../cache/kv_cache.dart';
import '../core/ops.dart';
import '../core/tensor.dart';
import 'attention.dart';
import 'ffn.dart';
import 'layer_norm.dart';
import 'rope.dart'; // Add this import if RoPE is defined in rope.dart

class TransformerBlock {
  final LayerNorm ln1;
  final LayerNorm ln2;
  final MultiHeadAttention mha;
  final FeedForward ffn;

  TransformerBlock(int dModel, int nHeads, {int ffnMult = 4, bool rope = false})
      : ln1 = LayerNorm(dModel),
        ln2 = LayerNorm(dModel),
        mha = MultiHeadAttention(dModel, nHeads, rope: rope ? const RoPE(RoPEConfig()) : null),
        ffn = FeedForward(dModel, hiddenMult: ffnMult);

  Tensor2D forward(Tensor2D x, {KVCache? cache}) {
    final x1 = ln1.forward(x);
    final attn = mha.forward(x1, cache: cache);
    final res1 = Ops.add(x, attn);
    final x2 = ln2.forward(res1);
    final f = ffn.forward(x2);
    return Ops.add(res1, f);
  }
}
