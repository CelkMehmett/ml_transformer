// lib/src/sampling/sampler.dart
// Top-k / Top-p (nucleus) sampling with temperature & repetition penalty.

import 'dart:math' as math;
import 'dart:typed_data';

class SamplerConfig {
  final double temperature; // >0
  final int topK; // 0 disables
  final double topP; // 0<topP<=1
  final double repetitionPenalty; // >=1
  final int penaltyWindow; // how many recent tokens to consider

  const SamplerConfig({
    this.temperature = 1.0,
    this.topK = 0,
    this.topP = 1.0,
    this.repetitionPenalty = 1.0,
    this.penaltyWindow = 64,
  });
}

class Sampler {
  final SamplerConfig cfg;
  final math.Random _rng;
  Sampler(this.cfg, {int seed = 1337}) : _rng = math.Random(seed);

  int sampleNext(Float64List logits, List<int> recent) {
    // Apply repetition penalty
    if (cfg.repetitionPenalty > 1.0 && recent.isNotEmpty) {
      final set = recent.length > cfg.penaltyWindow
          ? recent.sublist(recent.length - cfg.penaltyWindow)
          : recent;
      final seen = Set<int>.from(set);
      for (final id in seen) {
        if (id >= 0 && id < logits.length) {
          logits[id] /= cfg.repetitionPenalty; // simple variant
        }
      }
    }

    // Temperature scaling
    final temp = cfg.temperature.clamp(1e-6, 1000.0);
    for (var i = 0; i < logits.length; i++) {
      logits[i] /= temp;
    }

    // Build candidate list (id, logit)
    final List<_Tok> toks = [
      for (var i = 0; i < logits.length; i++) _Tok(i, logits[i])
    ];

    // Top-K filter
    if (cfg.topK > 0 && cfg.topK < toks.length) {
      toks.sort((a, b) => b.logit.compareTo(a.logit));
      toks.removeRange(cfg.topK, toks.length);
    }

    // Convert to probs with softmax on remaining
    final maxv = toks.fold<double>(-double.infinity, (m, t) => m > t.logit ? m : t.logit);
    var sum = 0.0;
    for (final t in toks) {
      t.prob = math.exp(t.logit - maxv);
      sum += t.prob;
    }

    // Top-P nucleus
    if (cfg.topP < 1.0) {
      toks.sort((a, b) => b.prob.compareTo(a.prob));
      var cum = 0.0;
      final kept = <_Tok>[];
      for (final t in toks) {
        kept.add(t);
        cum += t.prob / sum;
        if (cum >= cfg.topP) break;
      }
      // renormalize
      sum = kept.fold<double>(0.0, (s, t) => s + t.prob);
      for (final t in kept) {
        t.prob /= sum;
      }
      return _draw(kept);
    }

    // Renormalize for general case
    for (final t in toks) {
      t.prob /= sum;
    }
    return _draw(toks);
  }

  int _draw(List<_Tok> toks) {
    var r = _rng.nextDouble();
    for (final t in toks) {
      if (r <= t.prob) return t.id;
      r -= t.prob;
    }
    return toks.last.id; // numeric fallback
  }
}

class _Tok {
  final int id;
  final double logit;
  double prob;
  _Tok(this.id, this.logit) : prob = 0.0;
}
