// example/demo_train_quant_onnx.dart
// Gerçekten çalışan mini eğitim, quantization ve ONNX import örneği

import '../lib/src/core/tensor.dart';
import '../lib/src/core/autograd.dart';
import '../lib/src/core/quantization.dart';
import '../lib/src/core/onnx_import.dart';

void main() {
  // --- Mini eğitim döngüsü (mikroskobik) ---
  final x = Tensor2D.fromNestedList([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
  ]);
  final y = Tensor2D.fromNestedList([
    [2.0],
    [4.0],
    [6.0],
    [8.0],
  ]);
  final w = Variable(Tensor2D.fromNestedList([
    [0.5],
  ]));
  final b = Variable(Tensor2D.fromNestedList([
    [0.0],
  ]));
  final adamw = AdamW(lr: 0.1);

  for (var epoch = 0; epoch < 100; epoch++) {
    // Forward: y_pred = x * w + b
    final yPred = Tensor2D.zeros(x.rows, 1);
    for (var i = 0; i < x.rows; i++) {
      yPred.data[i] = x.data[i] * w.value.data[0] + b.value.data[0];
    }
    // Loss: MSE
    double loss = 0.0;
    for (var i = 0; i < x.rows; i++) {
      final diff = yPred.data[i] - y.data[i];
      loss += diff * diff;
      // Backward (dL/dw, dL/db)
      w.grad.data[0] += 2 * diff * x.data[i];
      b.grad.data[0] += 2 * diff;
    }
    loss /= x.rows;
    // Update
    adamw.step([w, b]);
    // Sıfırla grad
    w.grad.data[0] = 0.0;
    b.grad.data[0] = 0.0;
    if (epoch % 10 == 0) {
      print('Epoch $epoch: Loss=$loss, w=${w.value.data[0].toStringAsFixed(4)}, b=${b.value.data[0].toStringAsFixed(4)}');
    }
  }

  // --- Quantization örneği ---
  final scale = 0.1;
  final quant = Quantization.quantizeInt8(w.value, scale: scale);
  print('Quantized w: $quant');
  final dequant = Quantization.dequantizeInt8(quant, 1, 1, scale);
  print('Dequantized w: ${dequant.data[0].toStringAsFixed(4)}');

  // --- ONNX import örneği ---
  final onnx = ONNXImporter();
  try {
    onnx.import('model.onnx');
  } catch (e) {
    print('ONNX import: $e');
  }
}
