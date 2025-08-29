import 'package:test/test.dart';
import 'package:ml_transformer/src/core/gru.dart';

void main() {
  test('GRU forward with zero weights has predictable behavior', () {
    final inputSize = 2;
    final hiddenSize = 3;
    final gru = GRU(inputSize, hiddenSize);
    // zero weights/bias
    for (var i = 0; i < gru.w_ih.data.length; i++) gru.w_ih.data[i] = 0.0;
    for (var i = 0; i < gru.w_hh.data.length; i++) gru.w_hh.data[i] = 0.0;
    for (var i = 0; i < gru.b.data.length; i++) gru.b.data[i] = 0.0;

    final seq = [
      [1.0, 0.0],
      [0.0, 1.0],
    ];
    final h0 = List<double>.filled(hiddenSize, 0.0);
    final out = gru.forward(seq, h0);
    // With zero weights/bias, r = sigmoid(0)=0.5, z=0.5, n=tanh(0)=0 => newH = (1-0.5)*0 + 0.5*h = 0
    expect(out.length, seq.length);
    for (final v in out) {
      expect(v.length, hiddenSize);
      for (final val in v) expect(val, closeTo(0.0, 1e-12));
    }
  });
}
