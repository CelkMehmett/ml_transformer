import 'package:test/test.dart';
import 'package:ml_transformer/src/core/rnn.dart';
import 'package:ml_transformer/src/core/gru.dart';
import 'package:ml_transformer/src/core/lstm.dart';

void main() {
  test('RNN/GRU/LSTM batched forward shape checks', () {
    final batch = 2;
    final seqLen = 3;
    final inputSize = 4;
    final hiddenSize = 5;

    final rnn = RNN(inputSize, hiddenSize);
    final gru = GRU(inputSize, hiddenSize);
    final lstm = LSTM(inputSize, hiddenSize);

    final xb = List.generate(batch, (_) => List.generate(seqLen, (_) => List<double>.filled(inputSize, 0.1)));
    final h0b = List.generate(batch, (_) => List<double>.filled(hiddenSize, 0.0));
    final c0b = List.generate(batch, (_) => List<double>.filled(hiddenSize, 0.0));

    final rOut = rnn.forwardBatch(xb, h0b);
    final gOut = gru.forwardBatch(xb, h0b);
    final lOut = lstm.forwardBatch(xb, h0b, c0b);

    expect(rOut.length, batch);
    expect(gOut.length, batch);
    expect(lOut.length, batch);
    for (var b = 0; b < batch; b++) {
      expect(rOut[b].length, seqLen);
      expect(gOut[b].length, seqLen);
      expect(lOut[b].length, seqLen);
      expect(rOut[b][0].length, hiddenSize);
      expect(gOut[b][0].length, hiddenSize);
      expect(lOut[b][0].length, hiddenSize);
    }
  });
}
