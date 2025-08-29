import 'package:test/test.dart';
import 'package:ml_transformer/src/core/gradcheck.dart';

void main() {
  test('GradCheck numeric gradient matches analytic for f(x)=x0^2 + 3*x1', () {
    final f = (List<double> p) => p[0] * p[0] + 3.0 * p[1];
    final params = [1.3, -0.7];
    final analytic = [2 * params[0], 3.0];
    final ok = GradCheck.check(f, params, analytic, tol: 1e-5);
    expect(ok, isTrue);
  });
}
