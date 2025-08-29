// lib/src/core/batchnorm.dart
// Basit BatchNorm katmanı

import 'dart:math';

class BatchNorm {
  final int dim;
  List<double> gamma;
  List<double> beta;
  double eps;

  BatchNorm(this.dim, {this.eps = 1e-5})
      : gamma = List.filled(dim, 1.0),
        beta = List.filled(dim, 0.0);

  List<double> forward(List<double> x) {
    final mean = x.reduce((a, b) => a + b) / x.length;
    final varSum = x.fold(0.0, (sum, xi) => sum + (xi - mean) * (xi - mean));
    final invStd = 1.0 / sqrt(varSum / x.length + eps);
    return [for (var i = 0; i < x.length; i++) (x[i] - mean) * invStd * gamma[i] + beta[i]];
  }
}
