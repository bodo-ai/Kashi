# AGENTS.md

- Use `pixi install --locked` and `pixi run` for development. After C++ or CMake changes, run `pixi run python -m pip install --no-deps -e .` before Python tests that import `kashi._native`.
- Run affected tests with `pixi run test-python <path-or-nodeid>` or `pixi run test-cpp`; lint with `pixi run lint`. PRs require >90% changed executable line coverage in gated sources. See [README.md](README.md#coverage) for GPU exclusions; CPU tests do not verify CUDA execution.
- Include an architecture overview and reviewer guide in PR descriptions calling out risky/complex code that needs close human review.
- If you are corrected by the user try to suggest a way the correction could be made deterministically, such as a linter rule or merge gate.

## Coding Style

### Comment Conventions

In general, comments should be one short line. Only in exceptional situations should comments be more than one short line. Code should be mostly self-descriptive and too many large comments make code harder to read and understand.
Comments should describe why, not what.

Avoid adding comments specific to how a change was made to the code that relates to a specific issue. For example, a comment like "add +1 to fix an off-by-one error" is not relevant to understanding the code. Such comments related to specific issues that were addressed belong in a PR description or commit message, not in the code itself.

Compiler passes and FX Graph transformations need an example before and after snippet to illustrate the transformation.
