// lib/src/models/gpt.dart — Decoder-only GPT with RoPE + KV cache + sampling

import 'dart:typed_data';
import '../core/tensor.dart';
import '../core/ops.dart';
import '../nn/embedding.dart';
import '../nn/layer_norm.dart';
import '../nn/block.dart';
import '../cache/kv_cache.dart';
import '../sampling/sampler.dart';

class GPTConfig {
  final int vocabSize;
  final int maxSeqLen;
  final int dModel;
  final int nHeads;
  final int nLayers;
  final int ffnMult;
  final bool tieWeights;
  final bool rope;

  const GPTConfig({
    required this.vocabSize,
    required this.maxSeqLen,
    required this.dModel,
    required this.nHeads,
    required this.nLayers,
    this.ffnMult = 4,
    this.tieWeights = true,
    this.rope = true,
  });
}

class GPTModel {
  final GPTConfig cfg;
  final Embedding tokEmb;
  final Embedding posEmb;
  final List<TransformerBlock> blocks;
  final LayerNorm lnF;
  final LinearLMHead head;
  final List<KVCache> _kv; // one per layer

  GPTModel(this.cfg)
      : tokEmb = Embedding(cfg.vocabSize, cfg.dModel),
        posEmb = Embedding(cfg.maxSeqLen, cfg.dModel),
        blocks = List.generate(
            cfg.nLayers,
            (_) => TransformerBlock(cfg.dModel, cfg.nHeads,
                ffnMult: cfg.ffnMult, rope: cfg.rope)),
        lnF = LayerNorm(cfg.dModel),
        head = LinearLMHead(cfg.dModel, cfg.vocabSize),
        _kv = List.generate(cfg.nLayers, (_) => KVCache(cfg.nHeads, cfg.dModel ~/ cfg.nHeads)) {
    if (cfg.tieWeights) {
      head.tieTo(tokEmb);
    }
  }

  /// Forward pass (no sampling): returns logits (T, vocab)
  Tensor2D forward(List<int> tokens) {
    final T = tokens.length;
    if (T > cfg.maxSeqLen) {
      throw ArgumentError('sequence length $T exceeds max ${cfg.maxSeqLen}');
    }
    var x = tokEmb.lookup(tokens);
    final p = posEmb.lookup(List<int>.generate(T, (i) => i));
    x = Ops.add(x, p);
    for (var l = 0; l < blocks.length; l++) {
      x = blocks[l].forward(x, cache: null);
    }
    x = lnF.forward(x);
    return head.forward(x);
  }

  /// Generate token ids using [sampler] and optional callback per step.
  List<int> generate(List<int> prompt, int maxNewTokens, Sampler sampler,
      {void Function(int token, int step)? onToken}) {
    final ids = List<int>.from(prompt);

    // Prefill with prompt (build KV cache)
    if (ids.isNotEmpty) {
      _prefill(ids);
    }

    for (var step = 0; step < maxNewTokens; step++) {
      final next = _decodeStep(ids);
      final chosen = sampler.sampleNext(next, ids);
      ids.add(chosen);
      onToken?.call(chosen, step);
      // Update KV with last token context already handled in _decodeStep
    }
    return ids;
  }

  // ---- internals ----

  void _prefill(List<int> ids) {
    var x = tokEmb.lookup(ids);
    final p = posEmb.lookup(List<int>.generate(ids.length, (i) => i));
    x = Ops.add(x, p);
    for (var l = 0; l < blocks.length; l++) {
      x = blocks[l].forward(x, cache: _kv[l]);
    }
    // lnF/head only needed for logits, not cache priming
  }

  /// Returns logits of shape (vocab) for the next token (last position).
  Float64List _decodeStep(List<int> ids) {
    // Only pass the last token embedding through the stack using KV cache.
    final t = ids.isEmpty ? 0 : ids.length;
    final lastId = ids.isEmpty ? 0 : ids.last;
    var x = tokEmb.lookup([lastId]); // (1, d)
    final p = posEmb.lookup([t == 0 ? 0 : (t - 1)]); // position index
    x = Ops.add(x, p);
    for (var l = 0; l < blocks.length; l++) {
      x = blocks[l].forward(x, cache: _kv[l]);
    }
    x = lnF.forward(x);
    final logits = head.forward(x); // (1, vocab)
    final row = Float64List(logits.cols);
    final base = 0; // first (and only) row
    for (var j = 0; j < logits.cols; j++) {
      row[j] = logits.data[base + j];
    }
    return row;
  }
}

// Lightweight LM head that can tie weights to token embedding.
class LinearLMHead {
  final int inFeatures;
  final int outFeatures;
  final Tensor2D w; // (in,out)
  final Float64List b; // (out)

  LinearLMHead(this.inFeatures, this.outFeatures)
      : w = Tensor2D.zeros(inFeatures, outFeatures),
        b = Float64List(outFeatures);

  void tieTo(Embedding emb) {
    if (emb.dim != inFeatures || emb.vocabSize != outFeatures) {
      throw ArgumentError('tieWeights: shape mismatch');
    }
    // Copy transpose: emb.weight: (vocab, dim) -> (dim, vocab)
    final t = _transpose(emb.weight);
    for (var i = 0; i < w.data.length; i++) {
      w.data[i] = t.data[i];
    }
  }

  Tensor2D forward(Tensor2D x) {
    // y = x @ w + b
    final y = Ops.matmul(x, w);
    for (var i = 0; i < x.rows; i++) {
      final base = i * y.cols;
      for (var j = 0; j < y.cols; j++) {
        y.data[base + j] += b[j];
      }
    }
    return y;
  }

  Tensor2D _transpose(Tensor2D a) {
    final out = Tensor2D.zeros(a.cols, a.rows);
    for (var i = 0; i < a.rows; i++) {
      for (var j = 0; j < a.cols; j++) {
        out.setAt(j, i, a.getAt(i, j));
      }
    }
    return out;
  }
}
