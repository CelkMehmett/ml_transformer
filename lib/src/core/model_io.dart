// lib/src/core/model_io.dart
// Model kaydetme ve yükleme fonksiyonları

import 'dart:io';
import 'dart:convert';
import 'tensor.dart';

class ModelIO {
  // ONNX export (demo, JSON format)
  static void exportToOnnx(String path, Map<String, dynamic> model) {
    // Gerçek ONNX için protobuf gerekir, burada JSON ile demo
    File(path).writeAsStringSync(jsonEncode(model));
  }
  // Tensor2D parametrelerini dosyaya kaydet
  static void saveTensor(String path, Tensor2D t) {
    final map = {
      'rows': t.rows,
      'cols': t.cols,
      'data': t.data.toList(),
    };
    File(path).writeAsStringSync(jsonEncode(map));
  }

  // Dosyadan Tensor2D parametresi yükle
  static Tensor2D loadTensor(String path) {
    final map = jsonDecode(File(path).readAsStringSync());
    final rows = (map['rows'] as num).toInt();
    final cols = (map['cols'] as num).toInt();
    final data = (map['data'] as List).map((e) => (e as num).toDouble()).toList();
    return Tensor2D.fromFlat(rows, cols, data);
  }

  // Save a map of named tensors to a JSON file
  static void saveModelWeights(String path, Map<String, Tensor2D> weights) {
    final out = <String, dynamic>{};
    weights.forEach((k, v) {
      out[k] = {'rows': v.rows, 'cols': v.cols, 'data': v.data.toList()};
    });
    File(path).writeAsStringSync(jsonEncode(out));
  }

  // Load a map of named tensors from a JSON file
  static Map<String, Tensor2D> loadModelWeights(String path) {
    final decoded = jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;
    final out = <String, Tensor2D>{};
    decoded.forEach((k, v) {
      final rows = (v['rows'] as num).toInt();
      final cols = (v['cols'] as num).toInt();
      final data = (v['data'] as List).map((e) => (e as num).toDouble()).toList();
      out[k] = Tensor2D.fromFlat(rows, cols, data);
    });
    return out;
  }
}
