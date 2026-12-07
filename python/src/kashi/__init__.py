"""Python package for the MLIR compiler project."""

from kashi import _iree_libs

# Must run before anything imports ``iree.compiler``.
_iree_libs.install()
