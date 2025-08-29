// lib/src/core/performance.dart
// Basit performans ve donanım desteği (SIMD, paralel)

import 'dart:isolate';

class Performance {
  // SIMD benzeri toplama (Dart'ta gerçek SIMD yok, demo)
  static double sum(List<double> x) {
    double s = 0.0;
    for (var i = 0; i < x.length; i += 4) {
      s += x[i];
      if (i + 1 < x.length) s += x[i + 1];
      if (i + 2 < x.length) s += x[i + 2];
      if (i + 3 < x.length) s += x[i + 3];
    }
    return s;
  }

  // Paralel toplama (Isolate ile)
  static Future<double> parallelSum(List<double> x) async {
    final receivePort = ReceivePort();
    await Isolate.spawn(_sumWorker, [x, receivePort.sendPort]);
    return await receivePort.first as double;
  }

  static void _sumWorker(List<dynamic> args) {
    final x = args[0] as List<double>;
    final sendPort = args[1] as SendPort;
    double s = 0.0;
    for (final v in x) {
      s += v;
    }
    sendPort.send(s);
  }
}
