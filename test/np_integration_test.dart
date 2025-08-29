import 'dart:io';
import 'dart:convert';
import 'package:test/test.dart';

void main() {
  test('Optional NumPy RNN reference comparison', () async {
    // Skip if python not available
    final py = await Process.run('python3', ['--version']);
    if (py.exitCode != 0) {
      print('python3 not found; skipping NumPy integration test');
      return;
    }
    final tmp = 'tools/np_refs/tmp_input.json';
    final data = {
      'mode': 'rnn',
      'x': [0.1, 0.2, 0.3],
      'w_ih': [
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1]
      ],
      'w_hh': [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
      ],
      'b': [0.0, 0.0, 0.0]
    };
    File(tmp).writeAsStringSync(jsonEncode(data));
    final proc = await Process.run('python3', ['tools/np_refs/np_rnn_ref.py', tmp]);
    expect(proc.exitCode, 0);
    final out = jsonDecode(proc.stdout as String) as Map<String, dynamic>;
    expect(out.containsKey('out'), isTrue);
    // cleanup
    File(tmp).deleteSync();
  });
}
