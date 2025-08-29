// lib/src/nn/attention.dart
// Multi-Head Self-Attention with optional RoPE + KV cache.

import 'dart:math' as math;
import '../core/tensor.dart';
import '../core/ops.dart';
import '../cache/kv_cache.dart';
import 'rope.dart';
import 'linear.dart';

class MultiHeadAttention {
  final int dModel;
  final int nHeads;
  final int headDim;
  final Linear wq;
  final Linear wk;
  final Linear wv;
  final Linear wo; // output proj
  final RoPE? rope;

  MultiHeadAttention(this.dModel, this.nHeads, {this.rope})
      : headDim = dModel ~/ nHeads,
        wq = Linear(dModel, dModel),
        wk = Linear(dModel, dModel),
        wv = Linear(dModel, dModel),
        wo = Linear(dModel, dModel) {
    if (dModel % nHeads != 0) {
      throw ArgumentError('dModel must be divisible by nHeads');
    }
  }

  // x: (T, dModel); if [cache] non-null and T==1, perform fast decode step.
  Tensor2D forward(Tensor2D x, {KVCache? cache}) {
    final T = x.rows;
    final q = wq.forward(x); // (T, dModel)
    final k = wk.forward(x);
    final v = wv.forward(x);

    // split per head
    final qs = _splitHeads(q);
    final ks = _splitHeads(k);
    final vs = _splitHeads(v);

    // apply RoPE to Q/K per head if configured
    if (rope != null) {
      for (var h = 0; h < nHeads; h++) {
        rope!.applyInPlace(qs[h]);
        rope!.applyInPlace(ks[h]);
      }
    }

    final List<Tensor2D> headsOut = [];

    if (cache != null && T == 1) {
      // decode step: attend to cached + current
      for (var h = 0; h < nHeads; h++) {
        final khCat = _concatRows(cache.getK(h), ks[h]);
        final attn = _scaledDotSoftmax(qs[h], khCat, causal: false);
        final vhCat = _concatRows(cache.getV(h), vs[h]);
        final outH = Ops.matmul(attn, vhCat); // (1, headDim)
        headsOut.add(outH);
      }
      // append current K/V into cache
      cache.append(ks, vs);
    } else {
      // prefill/full attention with causal mask
      for (var h = 0; h < nHeads; h++) {
        final attn = _scaledDotSoftmax(qs[h], ks[h], causal: true);
        final outH = Ops.matmul(attn, vs[h]); // (T, headDim)
        headsOut.add(outH);
      }
      // prime cache if provided
      if (cache != null) {
        cache.append(ks, vs);
      }
    }

    final concat = _catHeads(headsOut); // (T, dModel)
    return wo.forward(concat);
  }

  List<Tensor2D> _splitHeads(Tensor2D x) {
    final List<Tensor2D> out = [];
    for (var h = 0; h < nHeads; h++) {
      final start = h * headDim;
      final end = start + headDim;
      out.add(_sliceCols(x, start, end));
    }
    return out;
  }

  Tensor2D _sliceCols(Tensor2D x, int c0, int c1) {
    final out = Tensor2D.zeros(x.rows, c1 - c0);
    for (var i = 0; i < x.rows; i++) {
      final baseIn = i * x.cols + c0;
      final baseOut = i * out.cols;
      for (var j = 0; j < out.cols; j++) {
        out.data[baseOut + j] = x.data[baseIn + j];
      }
    }
    return out;
  }

  Tensor2D _catHeads(List<Tensor2D> xs) {
    final r = xs[0].rows;
    final totalC = xs.fold<int>(0, (s, t) => s + t.cols);
    final out = Tensor2D.zeros(r, totalC);
    var colOffset = 0;
    for (final x in xs) {
      for (var i = 0; i < r; i++) {
        final outBase = i * out.cols + colOffset;
        final xBase = i * x.cols;
        for (var j = 0; j < x.cols; j++) {
          out.data[outBase + j] = x.data[xBase + j];
        }
      }
      colOffset += x.cols;
    }
    return out;
  }

  Tensor2D _scaledDotSoftmax(Tensor2D q, Tensor2D k, {required bool causal}) {
    // q: (T, headDim), k: (T or L, headDim)
    final kt = Ops.transpose(k); // (headDim, L)
    var scores = Ops.matmul(q, kt); // (T, L)
    final scale = 1.0 / math.sqrt(headDim.toDouble());
    for (var i = 0; i < scores.data.length; i++) {
      scores.data[i] *= scale;
    }
    if (causal && q.rows == k.rows) {
      scores = Ops.applyCausalMask(scores);
    }
    return Ops.softmaxRows(scores);
  }

  Tensor2D _concatRows(Tensor2D a, Tensor2D b) {
    if (a.cols != b.cols) {
      throw ArgumentError('concatRows: col mismatch');
    }
    final out = Tensor2D.zeros(a.rows + b.rows, a.cols);
    // copy a
    for (var i = 0; i < a.rows; i++) {
      final dst = i * out.cols;
      final src = i * a.cols;
      for (var j = 0; j < a.cols; j++) {
        out.data[dst + j] = a.data[src + j];
      }
    }
    // copy b
    for (var i = 0; i < b.rows; i++) {
      final dst = (a.rows + i) * out.cols;
      final src = i * b.cols;
      for (var j = 0; j < b.cols; j++) {
        out.data[dst + j] = b.data[src + j];
      }
    }
    return out;
  }
}
