// lib/src/core/globalavgpool2d.dart
// Basit GlobalAveragePool2D katmanı

class GlobalAveragePool2D {
  // x: [batch][height][width][channels]
  // returns: [batch][channels]
  List<List<double>> forward(List<List<List<List<double>>>> x) {
    final batch = x.length;
    final channels = x[0][0][0].length;
    final out = List.generate(batch, (b) {
      final sums = List.filled(channels, 0.0);
      int count = 0;
      for (final row in x[b]) {
        for (final col in row) {
          for (var c = 0; c < channels; c++) {
            sums[c] += col[c];
          }
          count++;
        }
      }
      return [for (var c = 0; c < channels; c++) sums[c] / count];
    });
    return out;
  }
}
