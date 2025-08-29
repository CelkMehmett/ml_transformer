// lib/src/core/ffi_example.dart
// Minimal FFI scaffold example. This file shows how one might call a native
// `dot_product` function from tools/ffi/dot.c after compiling it to a shared lib.

import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:ffi/ffi.dart' as pkgffi;

typedef c_dot = ffi.Double Function(ffi.Pointer<ffi.Double> a, ffi.Pointer<ffi.Double> b, ffi.Uint64 n);
typedef DartDot = double Function(ffi.Pointer<ffi.Double> a, ffi.Pointer<ffi.Double> b, int n);

class FfiDot {
  late ffi.DynamicLibrary _lib;
  late DartDot dot;

  FfiDot() {
    final path = Platform.isLinux ? 'libdot.so' : 'dot.dll';
    _lib = ffi.DynamicLibrary.open(path);
    dot = _lib.lookupFunction<c_dot, DartDot>('dot_product');
  }

  double dotProduct(List<double> a, List<double> b) {
    final n = a.length;
  final pa = pkgffi.calloc<ffi.Double>(n);
  final pb = pkgffi.calloc<ffi.Double>(n);
    for (var i = 0; i < n; i++) {
      pa[i] = a[i];
      pb[i] = b[i];
    }
    final res = dot(pa, pb, n);
  pkgffi.calloc.free(pa);
  pkgffi.calloc.free(pb);
    return res;
  }
}
