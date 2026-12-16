# Local agentic-development workflow

This guide supports x64 Linux (including WSL2 Linux) and macOS with Bash, Git, Node.js LTS, and an organization-assigned GitHub Copilot seat. Developers may use any coding agent. Oh-my-pi (OMP) is the worked example.

CI authenticates separately with GitHub Actions' `GITHUB_TOKEN`. Do not copy a personal Copilot token, OAuth state, or developer credential into repository secrets.

## 1. Install a coding agent and Copilot CLI

### Linux

```bash
curl -fsSL https://omp.sh/install | sh
curl -fsSL https://gh.io/copilot-install | bash
```

### macOS

```bash
brew install can1357/tap/omp
brew install --cask copilot-cli
```

The upstream installers are authoritative: use their current instructions if these commands change. Confirm both commands are available:

```bash
omp --version
copilot --version
```

Start OMP from the repository and authenticate to GitHub Copilot through its supported login flow:

```bash
omp
# In OMP: /login github-copilot
```

In OMP, run `/model` and select an entitled `github-copilot/...` model. Then run a harmless read-only prompt such as:

```text
List the files at the repository root. Do not edit anything.
```

Authenticate Copilot CLI separately for local Roborev reviews:

```bash
copilot
# In Copilot CLI: /login
```

## 2. Install Superpowers

Install Superpowers for OMP using its plugin marketplace:

```bash
omp install git:github.com/obra/superpowers
```

Restart OMP and open `/extensions`. Its Skills view should list Superpowers skills such as `brainstorming`. Follow the workflow it enforces: use brainstorming to establish intent, approve a checked-in design before implementation, then produce an implementation plan.

### Repository documentation pass

The repository includes the team skill [`documenting-code-changes`](../../.agents/skills/documenting-code-changes/SKILL.md). Its project-local `.agents/skills/<name>/SKILL.md` layout is discovered by OMP and Copilot CLI; no personal installation or changes to the upstream Superpowers plugin are needed. The skill becomes available to teammates when these repository changes are committed and pulled.

`AGENTS.md` requires this separate pass after implementation and before final verification and completion. Only skill metadata and the short trigger are persistent context; the detailed commenting standards are loaded on demand for the pass, not imported into every prompt. The pass reviews the changed code, updates its comments and directly affected documentation, and includes before/after IR for compiler transformations.

After pulling a newly added skill, start a new OMP session; in an existing Copilot CLI session, use `/skills reload`. In OMP, `/skill:documenting-code-changes` explicitly invokes the pass. In either tool, an explicit request to use `documenting-code-changes` also selects it. These are agent workflow instructions, not a Git hook or a CI-enforced documentation check.

## 3. Install and initialize Roborev

### Linux or macOS

```bash
curl -fsSL https://roborev.io/install.sh | bash
roborev version
```

From the repository root, initialize the local daemon and Git hooks:

```bash
roborev init --agent copilot
roborev status
```

This repository tracks `.roborev.toml`, which selects Copilot CLI and records the initial review policy. Keep it on the default branch so local reviews share the same guidance.

Run the first review manually:

```bash
roborev review
roborev wait
roborev show
roborev status
```

Roborev is local-only. No GitHub Actions workflow invokes it.


## 4. PR Reviews

The GitHub Copilot CI personas produce advisory findings, but successful completion of the applicable reviews is required for merge.

Post an exact `/review` as a new PR conversation comment. The PR must be open, non-draft, and from the same repository. The workflow compares the PR head with its merge base, as GitHub does for the PR diff. Changes under `specs/` receive the three specification reviews, excluding individually unchanged specs whose reviews are already complete. Review findings concern the selected changes and their effects, not unrelated pre-existing requirements; the full selected specs and linked documents provide context. Changes elsewhere receive general review; when the PR also changes specs, conformance review compares the implementation with those specs. No governing-spec declaration is required. Pushes do not request another review; post a new comment for the new head.

Published persona comments, job summaries, and artifacts contain the final review response, not the agent's intermediate messages or tool activity. The publisher skips empty or whitespace-only responses; the review job fails if Copilot produces no nonempty final response.

