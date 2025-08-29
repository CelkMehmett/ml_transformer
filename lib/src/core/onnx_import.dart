// lib/src/core/onnx_import.dart
// Basic ONNX import bridge (stub)

import 'dart:io';
import 'dart:convert';

class ONNXImporter {
  // Basic ONNX import bridge (experimental, for real use see protobuf packages)

  Map<String, dynamic> modelParams = {};
  List<Map<String, dynamic>> layers = [];

  void import(String filePath) {
    // Simulate ONNX parsing: read JSON (for demo), map layers
    if (!File(filePath).existsSync()) {
      throw Exception('ONNX file not found: $filePath');
    }
    final content = File(filePath).readAsStringSync();
    final json = jsonDecode(content);
    // Cast to correct types
    final rawModel = json['model'] ?? {};
    if (rawModel is Map) {
      modelParams = rawModel.map((k, v) => MapEntry(k.toString(), v));
    } else {
      modelParams = {};
    }
    final rawLayers = json['layers'] ?? [];
    if (rawLayers is List) {
      layers = rawLayers.map<Map<String, dynamic>>((e) {
        if (e is Map) {
          return e.map((k, v) => MapEntry(k.toString(), v));
        } else {
          return <String, dynamic>{};
        }
      }).toList();
    } else {
      layers = [];
    }
    print('Imported model params: $modelParams');
    print('Imported layers:');
    for (final l in layers) {
      print('Layer: ${l['type']} params: ${l['params']}');
    }
  }

  // Layer mapping: convert ONNX layer to Dart model layer
  dynamic mapLayer(Map<String, dynamic> layer) {
    final type = layer['type'];
    final params = layer['params'];
    // Example: map Linear, Conv, etc.
    switch (type) {
      case 'Linear':
        // return Linear(params['in'], params['out']);
        return 'Linear(${params['in']}, ${params['out']})';
      case 'Conv2D':
        return 'Conv2D(${params['filters']}, ${params['kernel']})';
      default:
        return 'UnknownLayer($type)';
    }
  }
}
