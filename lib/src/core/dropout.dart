// lib/src/core/dropout.dart
// Basit Dropout katmanı

import 'dart:math' as math;

class Dropout {
  final double rate;
  final math.Random _rng;

  Dropout(this.rate, {int seed = 42}) : _rng = math.Random(seed);

  // x: List<double> veya List<List<double>>
  List<double> forward(List<double> x, {bool training = true}) {
    if (!training) return x;
    return [for (final v in x) _rng.nextDouble() < rate ? 0.0 : v];
  }

  List<List<double>> forward2D(List<List<double>> x, {bool training = true}) {
    if (!training) return x;
    return [for (final row in x) forward(row, training: training)];
  }
}
