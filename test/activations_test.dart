import 'package:test/test.dart';
import 'package:ml_transformer/src/core/activations.dart';

void main() {
  test('ReLU returns correct values', () {
    expect(Activations.relu(1.0), 1.0);
    expect(Activations.relu(-1.0), 0.0);
  });

  test('Sigmoid returns correct values', () {
    expect((Activations.sigmoid(0.0) - 0.5).abs() < 1e-6, true);
    expect((Activations.sigmoid(10.0) - 1.0).abs() < 1e-3, true);
    expect((Activations.sigmoid(-10.0)).abs() < 1e-3, true);
  });

  test('Tanh returns correct values', () {
    expect((Activations.tanh(0.0)).abs() < 1e-6, true);
    expect((Activations.tanh(10.0) - 1.0).abs() < 1e-3, true);
    expect((Activations.tanh(-10.0) + 1.0).abs() < 1e-3, true);
  });

  test('Softmax returns correct probabilities', () {
    final out = Activations.softmax([1.0, 2.0, 3.0]);
    final sum = out.reduce((a, b) => a + b);
    expect((sum - 1.0).abs() < 1e-6, true);
    expect(out[2] > out[1] && out[1] > out[0], true);
  });
}
