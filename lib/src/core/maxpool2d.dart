// lib/src/core/maxpool2d.dart
// Basit MaxPool2D katmanı

class MaxPool2D {
  final int poolSize;

  MaxPool2D(this.poolSize);

  // x: [batch][height][width][channels]
  // returns: [batch][newHeight][newWidth][channels]
  List<List<List<List<double>>>> forward(List<List<List<List<double>>>> x) {
    // Gerçek max pooling işlemi
    final batch = x.length;
    final height = x[0].length;
    final width = x[0][0].length;
    final channels = x[0][0][0].length;
    final newHeight = height ~/ poolSize;
    final newWidth = width ~/ poolSize;
    final out = List.generate(batch, (b) =>
      List.generate(newHeight, (i) =>
        List.generate(newWidth, (j) =>
          List.generate(channels, (c) {
            double maxVal = double.negativeInfinity;
            for (var di = 0; di < poolSize; di++) {
              for (var dj = 0; dj < poolSize; dj++) {
                final hi = i * poolSize + di;
                final wj = j * poolSize + dj;
                if (hi < height && wj < width) {
                  maxVal = x[b][hi][wj][c] > maxVal ? x[b][hi][wj][c] : maxVal;
                }
              }
            }
            return maxVal;
          })
        )
      )
    );
    return out;
  }
}
