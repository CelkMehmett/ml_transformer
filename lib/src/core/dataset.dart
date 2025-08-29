// lib/src/core/dataset.dart
// Basit veri yükleyici ve dataset API'si

import 'dart:io';
import 'tensor.dart';

class Dataset {
  final List<Tensor2D> features;
  final List<Tensor2D> labels;

  Dataset(this.features, this.labels);

  int get length => features.length;

  // Basit batch generator
  Iterable<Map<String, Tensor2D>> batches(int batchSize) sync* {
    for (var i = 0; i < length; i += batchSize) {
      final end = (i + batchSize < length) ? i + batchSize : length;
      yield {
        'features': _concat(features.sublist(i, end)),
        'labels': _concat(labels.sublist(i, end)),
      };
    }
  }

  // CSV'den veri yükleme (her satır: f1,f2,...,label)
  static Dataset fromCsv(String path, {int labelIndex = -1}) {
    final lines = File(path).readAsLinesSync();
    final features = <Tensor2D>[];
    final labels = <Tensor2D>[];
    for (final line in lines) {
      final parts = line.split(',').map((e) => double.parse(e)).toList();
      if (labelIndex < 0) labelIndex = parts.length - 1;
      final feat = parts.sublist(0, labelIndex);
      final label = [parts[labelIndex]];
      features.add(Tensor2D.fromNestedList([feat]));
      labels.add(Tensor2D.fromNestedList([label]));
    }
    return Dataset(features, labels);
  }

  Tensor2D _concat(List<Tensor2D> tensors) {
    if (tensors.isEmpty) return Tensor2D.zeros(0, 0);
    final rows = tensors.length;
    final cols = tensors[0].cols;
    final out = Tensor2D.zeros(rows, cols);
    for (var i = 0; i < rows; i++) {
      for (var j = 0; j < cols; j++) {
        out.data[i * cols + j] = tensors[i].data[j];
      }
    }
    return out;
  }
}
