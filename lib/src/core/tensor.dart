// lib/src/core/tensor.dart
// Minimal-but-fast 2D tensor with Float64List storage.

import 'dart:typed_data';
import 'dart:math' as math;

class Tensor2D {
  final int rows;
  final int cols;
  final Float64List data; // length = rows * cols, row-major

  Tensor2D(this.rows, this.cols, {Float64List? data})
      : data = data ?? Float64List(rows * cols) {
    assert(rows > 0 && cols > 0, 'rows and cols must be positive');
    assert(this.data.length == rows * cols,
        'data length must equal rows*cols');
  }

  factory Tensor2D.zeros(int rows, int cols) => Tensor2D(rows, cols);

  factory Tensor2D.fromNestedList(List<List<double>> x) {
    if (x.isEmpty || x[0].isEmpty) {
      throw ArgumentError('Input list must not be empty');
    }
    final r = x.length;
    final c = x[0].length;
    final out = Float64List(r * c);
    var k = 0;
    for (var i = 0; i < r; i++) {
      if (x[i].length != c) {
        throw ArgumentError('Jagged rows not allowed');
      }
      for (var j = 0; j < c; j++) {
        out[k++] = x[i][j];
      }
    }
    return Tensor2D(r, c, data: out);
  }

  factory Tensor2D.fromFlat(int rows, int cols, List<double> flat) {
    if (flat.length != rows * cols) {
      throw ArgumentError('flat length != rows*cols');
    }
    return Tensor2D(rows, cols, data: Float64List.fromList(flat));
  }

  /// Safe element accessors (bounds-checked by assert in debug)
  double getAt(int i, int j) {
    assert(i >= 0 && i < rows && j >= 0 && j < cols, 'Index out of bounds');
    return data[i * cols + j];
  }
  void setAt(int i, int j, double v) {
    assert(i >= 0 && i < rows && j >= 0 && j < cols, 'Index out of bounds');
    data[i * cols + j] = v;
  }

  /// Returns a copy of row i as Float64List
  Float64List row(int i) {
    assert(i >= 0 && i < rows, 'Row index out of bounds');
    final out = Float64List(cols);
    final base = i * cols;
    out.setRange(0, cols, data, base);
    return out;
  }

  /// In-place add another tensor with the same shape.
  void addInPlace(Tensor2D other) {
    if (other.rows != rows || other.cols != cols) {
      throw ArgumentError('shape mismatch in addInPlace');
    }
    for (var k = 0; k < data.length; k++) {
      data[k] += other.data[k];
    }
  }

  /// Fast vector * matrix multiply: vec (length = rows) * this (rows x cols)
  /// Returns a new List<double> length = cols.
  List<double> multiplyVector(List<double> vec) {
    if (vec.length != rows) throw ArgumentError('vec length must equal rows');
    final out = List<double>.filled(cols, 0.0);
    // Use local references for speed
    final localData = data;
    final r = rows;
    final c = cols;
    for (var col = 0; col < c; col++) {
      var acc = 0.0;
      for (var row = 0; row < r; row++) {
        acc += vec[row] * localData[row * c + col];
      }
      out[col] = acc;
    }
    return out;
  }

  /// Multiply a batch of vectors: vecs.length = batchSize, each vec length = rows
  /// Returns a list of length batchSize, each sublist length = cols.
  List<List<double>> multiplyBatch(List<List<double>> vecs) {
    if (vecs.any((v) => v.length != rows)) throw ArgumentError('vec length must equal rows');
    final batch = vecs.length;
    final out = List<List<double>>.generate(batch, (_) => List<double>.filled(cols, 0.0));
    final localData = data;
    final r = rows;
    final c = cols;
    for (var b = 0; b < batch; b++) {
      final vec = vecs[b];
      for (var col = 0; col < c; col++) {
        var acc = 0.0;
        for (var row = 0; row < r; row++) {
          acc += vec[row] * localData[row * c + col];
        }
        out[b][col] = acc;
      }
    }
    return out;
  }

  Tensor2D clone() => Tensor2D(rows, cols, data: Float64List.fromList(data));

  /// Fills with N(0, std^2)
  void randomNormal(double std, {int seed = 42}) {
    final rng = math.Random(seed);
    for (var i = 0; i < data.length; i += 2) {
      final u1 = rng.nextDouble().clamp(1e-12, 1.0);
      final u2 = rng.nextDouble();
      final r = math.sqrt(-2.0 * math.log(u1));
      final theta = 2.0 * math.pi * u2;
      data[i] = std * r * math.cos(theta);
      if (i + 1 < data.length) data[i + 1] = std * r * math.sin(theta);
    }
  }

  @override
  String toString() {
    return 'Tensor2D($rows,$cols)';
  }

  /// Returns a pretty string of the tensor's contents (for debugging)
  String pretty({int maxRows = 6, int maxCols = 6}) {
    final buf = StringBuffer();
    buf.writeln('Tensor2D($rows,$cols):');
    for (var i = 0; i < math.min(rows, maxRows); i++) {
      buf.write('[');
      for (var j = 0; j < math.min(cols, maxCols); j++) {
        buf.write(data[i * cols + j].toStringAsFixed(4));
        if (j < math.min(cols, maxCols) - 1) buf.write(', ');
      }
      if (cols > maxCols) buf.write(', ...');
      buf.write(']');
      buf.writeln();
    }
    if (rows > maxRows) buf.writeln('...');
    return buf.toString();
  }
}
