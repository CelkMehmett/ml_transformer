import 'package:test/test.dart';
import '../lib/src/core/tensor.dart';
import '../lib/src/core/quantization.dart';

void main() {
  test('Quantization and dequantization returns close value', () {
    final t = Tensor2D.fromNestedList([
      [1.0],
      [-1.0],
      [0.5],
    ]);
    final scale = 0.01;
    final q = Quantization.quantizeInt8(t, scale: scale);
    final dq = Quantization.dequantizeInt8(q, 3, 1, scale);
    for (var i = 0; i < t.data.length; i++) {
      expect((dq.data[i] - t.data[i]).abs() < 0.5, true);
    }
  });
}
