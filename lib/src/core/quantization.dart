// lib/src/core/quantization.dart
// INT8 quantization helpers

import 'tensor.dart';

class Quantization {
  // Quantize float tensor to int2
  static List<int> quantizeInt2(Tensor2D t, {double? scale}) {
    scale ??= _findScale(t, 1.0);
    return [for (var v in t.data) (v / scale).clamp(-2, 1).round()];
  }

  static Tensor2D dequantizeInt2(List<int> data, int rows, int cols, double scale) {
    final floats = [for (var v in data) v * scale];
    return Tensor2D.fromFlat(rows, cols, floats);
  }

  // Quantize float tensor to bfloat16 (BF16, demo)
  static List<int> quantizeBf16(Tensor2D t) {
    // Demo: float * 100, int'e çevir
    return [for (var v in t.data) (v * 100).toInt()];
  }

  static Tensor2D dequantizeBf16(List<int> data, int rows, int cols) {
    final floats = [for (var v in data) v / 100.0];
    return Tensor2D.fromFlat(rows, cols, floats);
  }
  // Quantize float tensor to int8
  static List<int> quantizeInt8(Tensor2D t, {double? scale}) {
    scale ??= _findScale(t, 127.0);
    return [for (var v in t.data) (v / scale).clamp(-128, 127).round()];
  }

  // Dequantize int8 to float tensor
  static Tensor2D dequantizeInt8(List<int> data, int rows, int cols, double scale) {
    final floats = [for (var v in data) v * scale];
    return Tensor2D.fromFlat(rows, cols, floats);
  }

  // Quantize float tensor to int4
  static List<int> quantizeInt4(Tensor2D t, {double? scale}) {
    scale ??= _findScale(t, 7.0);
    return [for (var v in t.data) (v / scale).clamp(-8, 7).round()];
  }

  // Dequantize int4 to float tensor
  static Tensor2D dequantizeInt4(List<int> data, int rows, int cols, double scale) {
    final floats = [for (var v in data) v * scale];
    return Tensor2D.fromFlat(rows, cols, floats);
  }

  // Quantize float tensor to fp16
  static List<int> quantizeFp16(Tensor2D t) {
    // Basit fp16: 16-bit float'e dönüştür (IEEE754 değil, demo amaçlı)
    return [for (var v in t.data) (v * 1000).toInt()];
  }

  static Tensor2D dequantizeFp16(List<int> data, int rows, int cols) {
    final floats = [for (var v in data) v / 1000.0];
    return Tensor2D.fromFlat(rows, cols, floats);
  }

  static double _findScale(Tensor2D t, double maxVal) {
    final maxAbs = t.data.fold<double>(0.0, (m, v) => v.abs() > m ? v.abs() : m);
    return maxAbs / maxVal;
  }
}
