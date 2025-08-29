// lib/src/core/conv2d.dart
// Basit Conv2D katmanı

import 'tensor.dart';

class Conv2D {
  final int inChannels;
  final int outChannels;
  final int kernelSize;
  final List<Tensor2D> weights; // [outChannels][kernelSize*kernelSize*inChannels]
  final List<double> bias;

  Conv2D(this.inChannels, this.outChannels, this.kernelSize)
      : weights = List.generate(outChannels, (_) => Tensor2D.zeros(kernelSize * kernelSize * inChannels, 1)),
        bias = List.filled(outChannels, 0.0);

  // x: [batch][height][width][inChannels]
  // returns: [batch][newHeight][newWidth][outChannels]
  List<List<List<List<double>>>> forward(List<List<List<List<double>>>> x) {
    final batch = x.length;
    final height = x[0].length;
    final width = x[0][0].length;
    final inC = inChannels;
    final outC = outChannels;
    final k = kernelSize;
    final newHeight = height - k + 1;
    final newWidth = width - k + 1;
    final out = List.generate(batch, (b) =>
      List.generate(newHeight, (i) =>
        List.generate(newWidth, (j) =>
          List.generate(outC, (oc) {
            double sum = 0.0;
            for (var ic = 0; ic < inC; ic++) {
              for (var ki = 0; ki < k; ki++) {
                for (var kj = 0; kj < k; kj++) {
                  sum += x[b][i + ki][j + kj][ic] * weights[oc].data[(ki * k + kj) * inC + ic];
                }
              }
            }
            sum += bias[oc];
            return sum;
          })
        )
      )
    );
    return out;
  }
}
