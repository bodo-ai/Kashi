# AGENTS.md

- Use `pixi install --locked` and `pixi run` for development. After C++ or CMake changes, run `pixi run build` before Python tests that import `kashi._native`.
- Run affected tests with `pixi run test-python <path-or-nodeid>` or `pixi run test-cpp`; lint with `pixi run lint`. PRs require >90% changed executable line coverage in gated sources. See [README.md](README.md#coverage) for GPU exclusions; CPU tests do not verify CUDA execution.
- Include an architecture overview and reviewer guide in PR descriptions calling out risky/complex code that needs close human review.
- If you are corrected by the user try to suggest a way the correction could be made deterministically, such as a linter rule or merge gate.

### Comment Conventions

AI assistants must not write code comments. Flag missing comments and documentation for a human author, including required docstrings for public APIs and non-trivial helper functions, as well as before-and-after examples for compiler passes and FX graph transformations.
