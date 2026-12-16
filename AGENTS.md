# AGENTS.md

- Use `pixi install --locked` and `pixi run` for development. After C++ or CMake changes, run `pixi run python -m pip install --no-deps -e .` before Python tests that import `kashi._native`.
- Run affected tests with `pixi run test-python <path-or-nodeid>` or `pixi run test-cpp`; lint with `pixi run lint`. PRs require >90% changed executable line coverage in gated sources. See [README.md](README.md#coverage) for GPU exclusions; CPU tests do not verify CUDA execution.
- Include an architecture overview and reviewer guide in PR descriptions calling out risky/complex code that needs close human review.
- If you are corrected by the user try to suggest a way the correction could be made deterministically, such as a linter rule or merge gate.

## Post-change documentation pass

After implementing code changes, load and run [documenting-code-changes](.agents/skills/documenting-code-changes/SKILL.md) as a separate pass before final verification and completion. Keep the detailed standards in that on-demand skill, not in persistent instructions or automatic imports.
