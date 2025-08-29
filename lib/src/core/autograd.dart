// lib/src/core/autograd.dart
// Mini autograd + AdamW optimizer

import 'dart:math' as math;
import 'tensor.dart';

class Variable {
  Tensor2D value;
  Tensor2D grad;
  Variable(this.value) : grad = Tensor2D.zeros(value.rows, value.cols);
}

class AdamW {
  final double lr;
  final double beta1;
  final double beta2;
  final double eps;
  final double weightDecay;
  final Map<Variable, Tensor2D> m = {};
  final Map<Variable, Tensor2D> v = {};
  int t = 0;

  AdamW({this.lr = 1e-3, this.beta1 = 0.9, this.beta2 = 0.999, this.eps = 1e-8, this.weightDecay = 0.01});

  void step(List<Variable> params) {
    t++;
    for (final p in params) {
      m[p] ??= Tensor2D.zeros(p.value.rows, p.value.cols);
      v[p] ??= Tensor2D.zeros(p.value.rows, p.value.cols);
      for (var i = 0; i < p.value.data.length; i++) {
        m[p]!.data[i] = beta1 * m[p]!.data[i] + (1 - beta1) * p.grad.data[i];
        v[p]!.data[i] = beta2 * v[p]!.data[i] + (1 - beta2) * p.grad.data[i] * p.grad.data[i];
        final mHat = m[p]!.data[i] / (1 - math.pow(beta1, t));
        final vHat = v[p]!.data[i] / (1 - math.pow(beta2, t));
        p.value.data[i] -= lr * (mHat / (math.sqrt(vHat) + eps) + weightDecay * p.value.data[i]);
      }
    }
  }
}

// Basit backward fonksiyonu ve mikroskobik eğitim örneği için opsiyonel eklemeler yapılabilir.
