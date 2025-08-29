import 'package:test/test.dart';
import '../lib/src/core/tensor.dart';
import '../lib/src/core/autograd.dart';

void main() {
  test('AdamW optimizer updates variable', () {
    final v = Variable(Tensor2D.fromNestedList([
      [1.0],
      [2.0],
    ]));
    v.grad.data[0] = 0.5;
    v.grad.data[1] = -0.5;
    final adamw = AdamW(lr: 0.1);
    adamw.step([v]);
    expect(v.value.data[0], isNot(equals(1.0)));
    expect(v.value.data[1], isNot(equals(2.0)));
  });
}
