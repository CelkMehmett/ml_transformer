// lib/src/nn/linear.dart

import 'dart:math' as math;
import 'dart:typed_data';
import '../core/tensor.dart';
import '../core/ops.dart';

class Linear {
  final int inFeatures;
  final int outFeatures;
  final Tensor2D w; // (in,out)
  final Float64List b; // (out)

  Linear(this.inFeatures, this.outFeatures,
      {Tensor2D? weight, Float64List? bias, int seed = 123})
      : w = weight ?? _xavier(inFeatures, outFeatures, seed: seed),
        b = bias ?? Float64List(outFeatures) {
    assert(inFeatures > 0 && outFeatures > 0);
  }

  static Tensor2D _xavier(int inF, int outF, {int seed = 123}) {
    final rng = math.Random(seed);
    final limit = math.sqrt(6.0 / (inF + outF));
    final data = List<double>.generate(
        inF * outF, (_) => (rng.nextDouble() * 2 - 1) * limit);
    return Tensor2D.fromFlat(inF, outF, data);
  }

  Tensor2D forward(Tensor2D x) {
    final y = Ops.matmul(x, w);
    return Ops.addRowwise(y, b);
  }
}
