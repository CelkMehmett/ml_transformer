// lib/src/core/activations.dart
// Yaygın aktivasyon fonksiyonları

import 'dart:math' as math;

class Activations {
  static double relu(double x) => x > 0 ? x : 0;
  static double sigmoid(double x) => 1.0 / (1.0 + math.exp(-x));
  static double tanh(double x) => (math.exp(x) - math.exp(-x)) / (math.exp(x) + math.exp(-x));
  static List<double> softmax(List<double> x) {
    final maxVal = x.reduce((a, b) => a > b ? a : b);
    final expVals = x.map((v) => math.exp(v - maxVal)).toList();
    final sumExp = expVals.reduce((a, b) => a + b);
    return expVals.map((v) => v / sumExp).toList();
  }
}
