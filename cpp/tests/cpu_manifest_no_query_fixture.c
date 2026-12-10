// The manifest test needs a loadable host library that deliberately does not
// export the IREE query symbol. Build one instead of relying on system library
// files, which may exist only in the dynamic linker cache on macOS.

/// Give the fixture a public symbol unrelated to the IREE query ABI.
__attribute__((visibility("default"))) int kashi_cpu_fixture_marker(void) {
  return 0;
}
