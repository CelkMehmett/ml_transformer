import 'package:test/test.dart';
import 'package:ml_transformer/src/core/lstm.dart';

void main() {
  test('LSTM forward shapes and zero-state behavior', () {
    final inputSize = 3;
    final hiddenSize = 4;
    final lstm = LSTM(inputSize, hiddenSize);
    // zero the weights and biases to get deterministic behavior
    for (var i = 0; i < lstm.w_ih.data.length; i++) lstm.w_ih.data[i] = 0.0;
    for (var i = 0; i < lstm.w_hh.data.length; i++) lstm.w_hh.data[i] = 0.0;
    for (var i = 0; i < lstm.b.data.length; i++) lstm.b.data[i] = 0.0;

    final seq = [
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
    ];
    final h0 = List<double>.filled(hiddenSize, 0.0);
    final c0 = List<double>.filled(hiddenSize, 0.0);
    final out = lstm.forward(seq, h0, c0);
    // With zero weights+bias, i,f,g,o = sigmoid(0)=0.5, tanh(0)=0, so newC = 0, newH = 0
    expect(out.length, seq.length);
    for (final v in out) {
      expect(v.length, hiddenSize);
      for (final val in v) expect(val, closeTo(0.0, 1e-12));
    }
  });
}
