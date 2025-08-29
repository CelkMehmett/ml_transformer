// lib/src/core/gradcheck.dart
// Simple finite-difference gradient checker

typedef ParamVector = List<double>;
typedef LossFn = double Function(ParamVector params);

class GradCheck {
  // numeric gradient via central differences
  static List<double> numericGrad(LossFn f, ParamVector params, {double eps = 1e-6}) {
    final n = params.length;
    final g = List<double>.filled(n, 0.0);
    for (var i = 0; i < n; i++) {
      final orig = params[i];
      params[i] = orig + eps;
      final f1 = f(params);
      params[i] = orig - eps;
      final f2 = f(params);
      params[i] = orig;
      g[i] = (f1 - f2) / (2 * eps);
    }
    return g;
  }

  // compare numeric and analytic grads
  static bool check(LossFn f, ParamVector params, ParamVector analytic, {double tol = 1e-4}) {
    final numg = numericGrad(f, params);
    for (var i = 0; i < params.length; i++) {
      if ((numg[i] - analytic[i]).abs() > tol) return false;
    }
    return true;
  }
}
