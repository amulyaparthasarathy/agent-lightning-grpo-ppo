# Workshop 1 · Prepare the local workspace

**Modal route** · [Itinerary](../READER_TRAINING.md#itinerary) · [Choose Modal or Tinker](choose-your-route.md)

This page installs the Modal reader client. Tinker readers should start with the [Tinker CPU client setup](tinker-calculator.md#1-set-up-the-cpu-client), which also installs the local agent and custom-loss dependencies.

Use a local Bash terminal on Linux, WSL2 or an existing Unix Workbench. By the end you will have a clean, identifiable checkout, a working reader client and a saved local session for the cloud workshop. Git and uv need network access for the initial clone and any uncached Python or package downloads. This page needs no provider account and submits no cloud work. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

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

## 3. Create the local reader session

A **profile** is a JSON file containing account names, storage paths, task settings and resource bounds. The committed calculator template supplies the pinned recipe. Make a local copy and define the short `reader` command used throughout the workshop:

```bash
mkdir -p .local
reader_dir=$(mktemp -d .local/reader-XXXXXX)
reader_template=examples/reader-profile.synthetic.json
reader_profile="$reader_dir/practice-profile.json"
cp "$reader_template" "$reader_profile"
reader() { .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"; }
printf 'Reader session: %s\n' "$reader_dir"
```

**Inspect:** save the printed directory, for example `.local/reader-Ab12Cd`. Open its `practice-profile.json` and find `fixture: true` and `task: calculator-v1`. These are example identities that the client refuses to submit. Workshop 4 will make a separate `profile.json` containing your actual allocation. No account, plan, Volume or worker has been created by this block.

The `reader` function reads the current value of `reader_profile` when called. Keep this terminal open so the later pages can use it. If you close it, [restore the saved session](09-recover-and-retain.md#restore-the-local-session); do not recreate the session just to recover its variables.

## Checkpoint

Continue when client help works, you have the clean commit ID, and your saved session contains the calculator template. A plan fingerprints the origin, revision, tracked source (including Markdown), profile and any asset manifest. Pulling a new revision or editing tracked files can invalidate it. Keep private outputs under the ignored `.local/` directory. [Source checks](../../experiment/reader_source.py)

**Next for cloud execution:** [Workshop 3 · Configure your accounts](03-provider-accounts.md). You can go directly there. The [optional Workshop 2 rehearsal](02-practice-plan.md) lets you inspect a plan before using accounts.

[Previous](../READER_TRAINING.md) · [Workshop index](../READER_TRAINING.md) · [Next](03-provider-accounts.md)
