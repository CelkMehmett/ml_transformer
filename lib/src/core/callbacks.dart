
/// Eğitim sırasında özel işlemler için temel callback sınıfı.
/// [onEpochBegin], [onEpochEnd], [onBatchEnd] fonksiyonları override edilebilir.
library;

class TrainingCallback {
  void onEpochBegin(int epoch) {}
  void onEpochEnd(int epoch, double loss) {}
  void onBatchEnd(int batch, double loss) {}
}

class EarlyStopping extends TrainingCallback {
  final int patience;
  final double minDelta;
  int _wait = 0;
  double? _bestLoss;
  bool stopped = false;

  EarlyStopping({this.patience = 5, this.minDelta = 1e-4});

  @override
  void onEpochEnd(int epoch, double loss) {
    if (_bestLoss == null || loss < _bestLoss! - minDelta) {
      _bestLoss = loss;
      _wait = 0;
    } else {
      _wait++;
      if (_wait >= patience) {
        stopped = true;
        print('Early stopping at epoch $epoch');
      }
    }
  }
}

class History {
  final List<double> losses = [];
  void logLoss(double loss) => losses.add(loss);
}
