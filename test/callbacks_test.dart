import 'package:test/test.dart';
import '../lib/src/core/callbacks.dart';

void main() {
  test('EarlyStopping stops after patience epochs', () {
    final cb = EarlyStopping(patience: 3, minDelta: 0.1);
    cb.onEpochEnd(0, 1.0);
    cb.onEpochEnd(1, 1.0);
    cb.onEpochEnd(2, 1.0);
    cb.onEpochEnd(3, 1.0);
    expect(cb.stopped, true);
  });

  test('History logs losses', () {
    final h = History();
    h.logLoss(0.5);
    h.logLoss(0.3);
    expect(h.losses.length, 2);
    expect(h.losses[0], 0.5);
    expect(h.losses[1], 0.3);
  });
}
