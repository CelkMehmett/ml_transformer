// lib/src/core/rnn.dart
// Simple RNN layer (vanilla tanh RNN)

import 'dart:math' as math;
import 'tensor.dart';
import '../core/activations.dart';

class RNN {
  final int inputSize;
  final int hiddenSize;
  Tensor2D w_ih; // input -> hidden (inputSize x hiddenSize)
  Tensor2D w_hh; // hidden -> hidden (hiddenSize x hiddenSize)
  Tensor2D b; // bias (1 x hiddenSize)

  RNN(this.inputSize, this.hiddenSize)
      : w_ih = Tensor2D.zeros(inputSize, hiddenSize),
        w_hh = Tensor2D.zeros(hiddenSize, hiddenSize),
        b = Tensor2D.zeros(1, hiddenSize) {
    // Xavier-ish init
    final std = 1.0 / math.sqrt(hiddenSize);
    w_ih.randomNormal(std);
    w_hh.randomNormal(std);
  }

  // helper: vec (len = rows) * mat (rows x cols) -> out len=cols
  List<double> _vecMat(List<double> vec, Tensor2D mat) {
    if (vec.length != mat.rows) {
      throw ArgumentError('vec length and mat.rows mismatch');
    }
    final out = List<double>.filled(mat.cols, 0.0);
    for (var c = 0; c < mat.cols; c++) {
      var acc = 0.0;
      for (var r = 0; r < mat.rows; r++) {
        acc += vec[r] * mat.getAt(r, c);
      }
      out[c] = acc;
    }
    return out;
  }

  // x: [seqLen][inputSize], h0: [hiddenSize]
  List<List<double>> forward(List<List<double>> x, List<double> h0) {
    if (h0.length != hiddenSize) {
      throw ArgumentError('h0 length must equal hiddenSize');
    }
    var h = List<double>.from(h0);
    final outputs = <List<double>>[];
    for (final xt in x) {
      if (xt.length != inputSize) throw ArgumentError('input size mismatch');
      final a = _vecMat(xt, w_ih);
      final b = _vecMat(h, w_hh);
      final out = List<double>.filled(hiddenSize, 0.0);
      for (var i = 0; i < hiddenSize; i++) {
        final bias = this.b.getAt(0, i);
        out[i] = Activations.tanh(a[i] + b[i] + bias);
      }
      h = out;
      outputs.add(List<double>.from(h));
    }
    return outputs;
  }
}

extension RNNBatching on RNN {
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

extension RNNSerialization on RNN {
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
