// lib/src/tokenizers/byte_tokenizer.dart
// Extremely simple byte-level tokenizer (UTF-8 code units passthrough).

class ByteTokenizer {
  final int vocabSize = 256; // 0-255

  List<int> encode(String text) {
    // Return UTF-8 code units clipped to 0..255
    final units = text.codeUnits;
    return [for (final u in units) (u & 0xFF)];
  }

  String decode(List<int> ids) {
    return String.fromCharCodes(ids.map((e) => e & 0xFF));
  }
}
