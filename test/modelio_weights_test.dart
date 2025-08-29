import 'dart:io';
import 'package:test/test.dart';
import 'package:ml_transformer/src/core/lstm.dart';
import 'package:ml_transformer/src/core/model_io.dart';

void main() {
  test('ModelIO save/load weights', () {
    final lstm = LSTM(2, 3);
    // create a sample weight map
    final map = lstm.toWeightMap('lstm1');
    final tmp = 'test_weights.json';
    ModelIO.saveModelWeights(tmp, map);
    final loaded = ModelIO.loadModelWeights(tmp);
    // verify keys and shapes
    expect(loaded.containsKey('lstm1.w_ih'), isTrue);
    expect(loaded['lstm1.w_ih']!.rows, lstm.w_ih.rows);
    expect(loaded['lstm1.w_ih']!.cols, lstm.w_ih.cols);
    // cleanup
    File(tmp).deleteSync();
  });
}
