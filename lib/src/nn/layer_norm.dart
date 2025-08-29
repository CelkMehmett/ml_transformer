// lib/src/nn/layer_norm.dart

import 'dart:math' as math;
import 'dart:typed_data';
import '../core/tensor.dart';

class LayerNorm {
  final int dim;
  final Float64List gamma; // scale
  final Float64List beta; // shift
  final double eps;

  LayerNorm(this.dim, {Float64List? gamma, Float64List? beta, this.eps = 1e-5})
      : gamma = gamma ?? Float64List.fromList(List.filled(dim, 1.0)),
        beta = beta ?? Float64List(dim) {
    assert(dim > 0);
  }

  Tensor2D forward(Tensor2D x) {
    final out = Tensor2D.zeros(x.rows, x.cols);
    final cols = x.cols;
    for (var i = 0; i < x.rows; i++) {
      final base = i * cols;
      var mean = 0.0;
      for (var j = 0; j < cols; j++) {
        mean += x.data[base + j];
      }
      mean /= cols;
      var varSum = 0.0;
      for (var j = 0; j < cols; j++) {
        final d = x.data[base + j] - mean;
        varSum += d * d;
      }
      final invStd = 1.0 / math.sqrt(varSum / cols + eps);
      for (var j = 0; j < cols; j++) {
        final norm = (x.data[base + j] - mean) * invStd;
        out.data[base + j] = norm * gamma[j] + beta[j];
      }
    }
    return out;
  }
}
