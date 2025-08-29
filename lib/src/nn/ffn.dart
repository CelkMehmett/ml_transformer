// lib/src/nn/ffn.dart — Position-wise feed-forward network with GELU

import 'dart:math' as math;
import '../core/tensor.dart';
import 'linear.dart';

class FeedForward {
  final Linear fc1;
  final Linear fc2;

  FeedForward(int dModel, {int hiddenMult = 4})
      : fc1 = Linear(dModel, dModel * hiddenMult),
        fc2 = Linear(dModel * hiddenMult, dModel);

  Tensor2D forward(Tensor2D x) {
    final h = fc1.forward(x);
    _geluInPlace(h);
    return fc2.forward(h);
  }

  void _geluInPlace(Tensor2D t) {
    for (var i = 0; i < t.data.length; i++) {
      final x = t.data[i];
      final inner = 0.7978845608 * (x + 0.044715 * x * x * x); // sqrt(2/pi)
      t.data[i] = 0.5 * x * (1.0 + _tanh(inner));
    }
  }

  double _tanh(double x) {
    final e1 = math.exp(x);
    final e2 = math.exp(-x);
    return (e1 - e2) / (e1 + e2);
  }
}
