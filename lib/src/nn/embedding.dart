// lib/src/nn/embedding.dart

import 'dart:math' as math;
import '../core/tensor.dart';

class Embedding {
  final int vocabSize;
  final int dim;
  final Tensor2D weight; // (vocab, dim)

  Embedding(this.vocabSize, this.dim, {Tensor2D? weight, int seed = 7})
      : weight = weight ?? _xavier(vocabSize, dim, seed: seed) {
    assert(vocabSize > 0 && dim > 0);
  }

  static Tensor2D _xavier(int a, int b, {int seed = 7}) {
    final rng = math.Random(seed);
    final limit = math.sqrt(6.0 / (a + b));
    final data = List<double>.generate(
        a * b, (_) => (rng.nextDouble() * 2 - 1) * limit);
    return Tensor2D.fromFlat(a, b, data);
  }

  Tensor2D lookup(List<int> tokens) {
    final T = tokens.length;
    final out = Tensor2D.zeros(T, dim);
    for (var i = 0; i < T; i++) {
      final id = tokens[i];
      if (id < 0 || id >= vocabSize) {
        throw RangeError('token id out of range: $id');
      }
      final srcBase = id * dim;
      final dstBase = i * dim;
      for (var j = 0; j < dim; j++) {
        out.data[dstBase + j] = weight.data[srcBase + j];
      }
    }
    return out;
  }
}
