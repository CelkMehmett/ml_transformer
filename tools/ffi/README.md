FFI scaffold
===============

This folder contains a tiny C implementation `dot.c` with a `dot_product` function and guidance on how to build and call it from Dart.

Build (Linux):

```bash
gcc -shared -fPIC tools/ffi/dot.c -o libdot.so
```

Then you can write a Dart FFI wrapper that loads `libdot.so` and calls `dot_product`.

Note: To allocate/free native memory from Dart you typically use `package:ffi` (add to `pubspec.yaml`) and `calloc`.
