// lib/src/core/ops.dart
// Core math ops for Tensor2D

import 'dart:math' as math;
import 'dart:typed_data';
import 'tensor.dart';

class Ops {
  static Tensor2D matmul(Tensor2D a, Tensor2D b) {
    if (a.cols != b.rows) {
      throw ArgumentError(
          'matmul mismatch: (${a.rows},${a.cols}) x (${b.rows},${b.cols})');
    }
    final out = Tensor2D.zeros(a.rows, b.cols);
    final aCols = a.cols;
    final bCols = b.cols;
    final ad = a.data;
    final bd = b.data;
    final od = out.data;
    for (var i = 0; i < a.rows; i++) {
      final ai = i * aCols;
      final oi = i * bCols;
      for (var k = 0; k < aCols; k++) {
        final aik = ad[ai + k];
        final bk = k * bCols;
        for (var j = 0; j < bCols; j++) {
          od[oi + j] += aik * bd[bk + j];
        }
      }
    }
    return out;
  }

  static Tensor2D add(Tensor2D a, Tensor2D b) {
    if (a.rows != b.rows || a.cols != b.cols) {
      throw ArgumentError('add: shape mismatch');
    }
    final out = Tensor2D.zeros(a.rows, a.cols);
    for (var i = 0; i < out.data.length; i++) {
      out.data[i] = a.data[i] + b.data[i];
    }
    return out;
  }

  static Tensor2D addRowwise(Tensor2D a, Float64List bias) {
    if (a.cols != bias.length) {
      throw ArgumentError('addRowwise: bias len != a.cols');
    }
    final out = a.clone();
    for (var i = 0; i < a.rows; i++) {
      final base = i * a.cols;
      for (var j = 0; j < a.cols; j++) {
        out.data[base + j] += bias[j];
      }
    }
    return out;
  }

  static Tensor2D mulElem(Tensor2D a, Tensor2D b) {
    if (a.rows != b.rows || a.cols != b.cols) {
      throw ArgumentError('mulElem: shape mismatch');
    }
    final out = Tensor2D.zeros(a.rows, a.cols);
    for (var i = 0; i < out.data.length; i++) {
      out.data[i] = a.data[i] * b.data[i];
    }
    return out;
  }

  static Tensor2D transpose(Tensor2D a) {
    final out = Tensor2D.zeros(a.cols, a.rows);
    for (var i = 0; i < a.rows; i++) {
      final base = i * a.cols;
      for (var j = 0; j < a.cols; j++) {
        out.setAt(j, i, a.data[base + j]);
      }
    }
    return out;
  }

  static Tensor2D applyCausalMask(Tensor2D scores) {
    // scores: (T,T); mask j>i to -inf
    final T = scores.rows;
    final out = scores.clone();
    const negInf = -1e9;
    for (var i = 0; i < T; i++) {
      for (var j = i + 1; j < T; j++) {
        out.setAt(i, j, negInf);
      }
    }
    return out;
  }

  static Tensor2D softmaxRows(Tensor2D x) {
    final out = Tensor2D.zeros(x.rows, x.cols);
    final od = out.data;
    final xd = x.data;
    final cols = x.cols;
    for (var i = 0; i < x.rows; i++) {
      final base = i * cols;
      var maxv = -double.infinity;
      for (var j = 0; j < cols; j++) {
        final v = xd[base + j];
        if (v > maxv) maxv = v;
      }
      var sum = 0.0;
      for (var j = 0; j < cols; j++) {
        final e = math.exp(xd[base + j] - maxv);
        od[base + j] = e;
        sum += e;
      }
      final inv = 1.0 / sum;
      for (var j = 0; j < cols; j++) {
        od[base + j] *= inv;
      }
    }
    return out;
  }
}
