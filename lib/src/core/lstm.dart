// Clean LSTM implementation

import 'dart:math' as math;
import 'tensor.dart';
import '../core/activations.dart';

class LSTM {
  final int inputSize;
  final int hiddenSize;
  Tensor2D w_ih; // inputSize x (4*hiddenSize)
  Tensor2D w_hh; // hiddenSize x (4*hiddenSize)
  Tensor2D b; // 1 x (4*hiddenSize)

  LSTM(this.inputSize, this.hiddenSize)
      : w_ih = Tensor2D.zeros(inputSize, hiddenSize * 4),
        w_hh = Tensor2D.zeros(hiddenSize, hiddenSize * 4),
        b = Tensor2D.zeros(1, hiddenSize * 4) {
    final std = 1.0 / math.sqrt(hiddenSize);
    w_ih.randomNormal(std);
    w_hh.randomNormal(std);
  }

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

  // x: [seqLen][inputSize], h0: [hiddenSize], c0: [hiddenSize]
  List<List<double>> forward(List<List<double>> x, List<double> h0, List<double> c0) {
    if (h0.length != hiddenSize || c0.length != hiddenSize) {
      throw ArgumentError('h0/c0 length must equal hiddenSize');
    }
    var h = List<double>.from(h0);
    var c = List<double>.from(c0);
    final outputs = <List<double>>[];
    for (final xt in x) {
      if (xt.length != inputSize) throw ArgumentError('input size mismatch');
      final xi = _vecMat(xt, w_ih);
      final hi = _vecMat(h, w_hh);
      final i = List<double>.filled(hiddenSize, 0.0);
      final f = List<double>.filled(hiddenSize, 0.0);
      final g = List<double>.filled(hiddenSize, 0.0);
      final o = List<double>.filled(hiddenSize, 0.0);
      for (var k = 0; k < hiddenSize; k++) {
        final bi = b.getAt(0, k);
        final bf = b.getAt(0, k + hiddenSize);
        final bg = b.getAt(0, k + 2 * hiddenSize);
        final bo = b.getAt(0, k + 3 * hiddenSize);
        i[k] = Activations.sigmoid(xi[k] + hi[k] + bi);
        f[k] = Activations.sigmoid(xi[k + hiddenSize] + hi[k + hiddenSize] + bf);
        g[k] = Activations.tanh(xi[k + 2 * hiddenSize] + hi[k + 2 * hiddenSize] + bg);
        o[k] = Activations.sigmoid(xi[k + 3 * hiddenSize] + hi[k + 3 * hiddenSize] + bo);
      }
      final newC = List<double>.filled(hiddenSize, 0.0);
      final newH = List<double>.filled(hiddenSize, 0.0);
      for (var k = 0; k < hiddenSize; k++) {
        newC[k] = f[k] * c[k] + i[k] * g[k];
        newH[k] = o[k] * Activations.tanh(newC[k]);
      }
      c = newC;
      h = newH;
      outputs.add(List<double>.from(h));
    }
    return outputs;
  }
}

extension LSTMBatching on LSTM {
  // x: [batch][seqLen][inputSize], h0: [batch][hiddenSize], c0: [batch][hiddenSize]
  List<List<List<double>>> forwardBatch(List<List<List<double>>> x, List<List<double>> h0, List<List<double>> c0) {
    if (x.length != h0.length || x.length != c0.length) throw ArgumentError('batch size mismatch');
    final batchSize = x.length;
    final outputs = List<List<List<double>>>.generate(batchSize, (_) => []);
    for (var b = 0; b < batchSize; b++) {
      outputs[b] = forward(x[b], h0[b], c0[b]);
    }
    return outputs;
  }
}

extension LSTMSerialization on LSTM {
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

