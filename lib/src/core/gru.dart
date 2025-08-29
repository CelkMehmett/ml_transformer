// lib/src/core/gru.dart
// Simple GRU layer

import 'dart:math' as math;
import 'tensor.dart';
import '../core/activations.dart';

class GRU {
  final int inputSize;
  final int hiddenSize;
  // weights: concatenated for gates where convenient
  Tensor2D w_ih; // input -> hidden (inputSize x 3*hiddenSize)
  Tensor2D w_hh; // hidden -> hidden (hiddenSize x 3*hiddenSize)
  Tensor2D b; // bias (1 x 3*hiddenSize)

  GRU(this.inputSize, this.hiddenSize)
      : w_ih = Tensor2D.zeros(inputSize, hiddenSize * 3),
        w_hh = Tensor2D.zeros(hiddenSize, hiddenSize * 3),
        b = Tensor2D.zeros(1, hiddenSize * 3) {
    final std = 1.0 / math.sqrt(hiddenSize);
    w_ih.randomNormal(std);
    w_hh.randomNormal(std);
  }

  List<double> _vecMat(List<double> vec, Tensor2D mat) {
    if (vec.length != mat.rows) throw ArgumentError('vec/mat mismatch');
    final out = List<double>.filled(mat.cols, 0.0);
    for (var c = 0; c < mat.cols; c++) {
      var acc = 0.0;
      for (var r = 0; r < mat.rows; r++) acc += vec[r] * mat.getAt(r, c);
      out[c] = acc;
    }
    return out;
  }

  // x: [seqLen][inputSize], h0: [hiddenSize]
  List<List<double>> forward(List<List<double>> x, List<double> h0) {
    if (h0.length != hiddenSize) throw ArgumentError('h0 length mismatch');
    var h = List<double>.from(h0);
    final outputs = <List<double>>[];
    for (final xt in x) {
      if (xt.length != inputSize) throw ArgumentError('input size mismatch');
      final xi = _vecMat(xt, w_ih); // length 3*hidden
      final hi = _vecMat(h, w_hh);
      // split into r, z, n (reset, update, new)
      final r = List<double>.filled(hiddenSize, 0.0);
      final z = List<double>.filled(hiddenSize, 0.0);
      final n = List<double>.filled(hiddenSize, 0.0);
      for (var i = 0; i < hiddenSize; i++) {
        final bi_r = b.getAt(0, i);
        final bi_z = b.getAt(0, i + hiddenSize);
        final bi_n = b.getAt(0, i + 2 * hiddenSize);
        r[i] = Activations.sigmoid(xi[i] + hi[i] + bi_r);
        z[i] = Activations.sigmoid(xi[i + hiddenSize] + hi[i + hiddenSize] + bi_z);
        // candidate
        n[i] = Activations.tanh(xi[i + 2 * hiddenSize] + (r[i] * hi[i + 2 * hiddenSize]) + bi_n);
      }
      final newH = List<double>.filled(hiddenSize, 0.0);
      for (var i = 0; i < hiddenSize; i++) {
        newH[i] = (1 - z[i]) * n[i] + z[i] * h[i];
      }
      h = newH;
      outputs.add(List<double>.from(h));
    }
    return outputs;
  }
}

extension GRUBatching on GRU {
  // x: [batch][seqLen][inputSize], h0: [batch][hiddenSize]
  List<List<List<double>>> forwardBatch(List<List<List<double>>> x, List<List<double>> h0) {
    if (x.length != h0.length) throw ArgumentError('batch size mismatch');
    final batchSize = x.length;
    final outputs = List<List<List<double>>>.generate(batchSize, (_) => []);
    for (var b = 0; b < batchSize; b++) {
      outputs[b] = forward(x[b], h0[b]);
    }
    return outputs;
  }
}

extension GRUSerialization on GRU {
  Map<String, Tensor2D> toWeightMap(String prefix) {
    return {
      '${prefix}.w_ih': w_ih,
      '${prefix}.w_hh': w_hh,
      '${prefix}.b': b,
    };
  }

  void fromWeightMap(Map<String, Tensor2D> map, String prefix) {
    final a = map['${prefix}.w_ih'];
    final hh = map['${prefix}.w_hh'];
    final bb = map['${prefix}.b'];
    if (a != null) w_ih = a;
    if (hh != null) w_hh = hh;
    if (bb != null) b = bb;
  }
}
