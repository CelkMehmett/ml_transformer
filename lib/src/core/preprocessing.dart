// lib/src/core/preprocessing.dart
// Basit veri augmentasyonu ve ön işleme fonksiyonları

import 'dart:math' as math;

class Preprocessing {
  // Görüntü için yatay çevirme
  static List<List<double>> flipHorizontal(List<List<double>> img) {
    return [for (final row in img) row.reversed.toList()];
  }

  // Görüntü için rastgele kırpma
  static List<List<double>> randomCrop(List<List<double>> img, int cropSize) {
    final h = img.length;
    final w = img[0].length;
    if (cropSize > h || cropSize > w) return img;
    final rnd = math.Random();
    final top = rnd.nextInt(h - cropSize + 1);
    final left = rnd.nextInt(w - cropSize + 1);
    return [for (var i = 0; i < cropSize; i++) img[top + i].sublist(left, left + cropSize)];
  }

  // Normalize (mean/std)
  static List<double> normalize(List<double> x, double mean, double std) {
    return [for (final v in x) (v - mean) / std];
  }

  // Metin için lower-case
  static String toLower(String text) => text.toLowerCase();

  // Tabular veri için min-max scaling
  static List<double> minMaxScale(List<double> x) {
    final minVal = x.reduce((a, b) => a < b ? a : b);
    final maxVal = x.reduce((a, b) => a > b ? a : b);
    return [for (final v in x) (v - minVal) / (maxVal - minVal)];
  }
}
