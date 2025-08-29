// lib/src/cache/kv_cache.dart
// Simple per-layer KV cache for decoding.

import '../core/tensor.dart';

class KVCache {
  final int nHeads;
  final int headDim;
  final List<Tensor2D> kHeads; // each (len, headDim)
  final List<Tensor2D> vHeads; // each (len, headDim)

  KVCache(this.nHeads, this.headDim)
      : kHeads = List.generate(nHeads, (_) => Tensor2D.zeros(0, headDim)),
        vHeads = List.generate(nHeads, (_) => Tensor2D.zeros(0, headDim));

  int get length => kHeads.isEmpty ? 0 : kHeads[0].rows;

  /// Append new key/value rows for each head (each arg shape (T, headDim)).
  void append(List<Tensor2D> kNew, List<Tensor2D> vNew) {
    if (kNew.length != nHeads || vNew.length != nHeads) {
      throw ArgumentError('KV append: head count mismatch');
    }
    for (var h = 0; h < nHeads; h++) {
      kHeads[h] = _concatRows(kHeads[h], kNew[h]);
      vHeads[h] = _concatRows(vHeads[h], vNew[h]);
    }
  }

  Tensor2D getK(int h) => kHeads[h];
  Tensor2D getV(int h) => vHeads[h];

  static Tensor2D _concatRows(Tensor2D a, Tensor2D b) {
    if (a.cols != b.cols) {
      throw ArgumentError('concat rows: col mismatch');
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
