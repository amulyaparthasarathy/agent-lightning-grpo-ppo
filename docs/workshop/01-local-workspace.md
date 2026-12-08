# Workshop 1 · Prepare the local workspace

Use a local Bash terminal on Linux, WSL2 or an existing Unix Workbench. By the end you should be able to ask the reader client for help from a clean, identifiable checkout. Git and uv need network access for the initial clone and any uncached Python or package downloads. You need no provider account. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

## 1. Open the repository root

Start in a directory you own. A full clone includes the Git history used to check the source. With an existing clean full clone, open its root and go straight to the history check.

```bash
git clone https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo.git
cd agent-lightning-grpo-ppo
```

```bash
git merge-base --is-ancestor 5c069f7e9cc23d03050d13360ce43e27e47e54aa HEAD
git rev-parse HEAD
git status --short
```

The first command should succeed silently. Save the commit printed by the second. The third should print nothing. A ZIP or a shallow clone may lack the required ancestor. If any check fails, preserve your existing files and use a clean full clone.

## 2. Install the local client

```bash
uv sync --locked --inexact --python 3.12
.venv/bin/python --version
.venv/bin/python scripts/reader_training.py --help
```

uv uses the repository lock and can install Python 3.12. Calling the interpreter by path also works without activating a virtual environment. Expect Python 3.12.x and commands including `plan`, `validate` and `stop-owned`. If help fails to import a package, check that you are at the root and that sync finished. The client includes Modal 1.6.3. The optional CPU harness has its own environment. Remote workers supply CUDA, Torch, VERL and vLLM. [Client dependencies](../../pyproject.toml)

**Ready for practice** when help works and you have the clean commit ID. Stay in this Bash terminal. A plan fingerprints the origin, revision, tracked source (including Markdown), profile and any asset manifest. Pulling a new revision or editing tracked files can invalidate it. Keep private outputs under the ignored `.local/` directory. [Source checks](../../experiment/reader_source.py)

[Previous](../READER_TRAINING.md) · [Workshop index](../READER_TRAINING.md) · [Next](02-practice-plan.md)
