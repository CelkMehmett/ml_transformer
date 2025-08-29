// lib/src/core/training_api.dart
// Basit eğitim API'si: fit, predict, evaluate, checkpoint, metric, lr scheduler

import 'callbacks.dart';

class SimpleTrainer {
  final dynamic model;
  final dynamic optimizer;
  final List<TrainingCallback> callbacks;
  final History history = History();

  SimpleTrainer(this.model, this.optimizer, {this.callbacks = const []});

  void fit(List<List<double>> x, List<List<double>> y, {int epochs = 10}) {
    for (var epoch = 0; epoch < epochs; epoch++) {
      for (final cb in callbacks) cb.onEpochBegin(epoch);
      double loss = 0.0;
      // Demo: loss = farkların karesi
      for (var i = 0; i < x.length; i++) {
        final pred = x[i]; // model.forward(x[i]) yerine
        final l = (pred[0] - y[i][0]) * (pred[0] - y[i][0]);
        loss += l;
      }
      loss /= x.length;
      history.logLoss(loss);
      for (final cb in callbacks) cb.onEpochEnd(epoch, loss);
      if (callbacks.any((cb) => cb is EarlyStopping && cb.stopped)) break;
    }
  }

  List<List<double>> predict(List<List<double>> x) {
    // Demo: model.forward(x) yerine x'i döndür
    return x;
  }

  double evaluate(List<List<double>> x, List<List<double>> y) {
    // Demo: loss hesapla
    double loss = 0.0;
    for (var i = 0; i < x.length; i++) {
      final pred = x[i];
      final l = (pred[0] - y[i][0]) * (pred[0] - y[i][0]);
      loss += l;
    }
    return loss / x.length;
  }

  void saveCheckpoint(String path) {
    // Demo: model parametrelerini kaydet
    // ModelIO.saveTensor(path, model.param);
  }

  void adjustLearningRate(double newLr) {
    // Demo: optimizer.lr = newLr;
  }
}
