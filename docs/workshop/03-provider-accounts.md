<a name="workshop-3--configure-modal-hugging-face-and-wb"></a>

# Connect your Modal, Hugging Face and W&B accounts

**[Run on Modal](../READER_TRAINING.md)** · Unit 2 of 8 · Next: [Describe your run and set a budget](04-profile-and-allocation.md)

Continue here from [Unit 1](01-local-workspace.md) to run the experiment in your own environment. You can skip the optional practice page. Use a provider browser for account actions and the local Bash terminal at the checkout root for the locked Modal client. You will select or create provider identities and a W&B project and configure a Secret. This page submits no worker. Fresh-account access, capacity and charges depend on your providers. The steps below follow their published documentation. Keep the session folder printed in Unit 1 for Unit 3. If you changed terminals, [restore the local session](09-recover-and-retain.md#restore-the-local-session).

A Modal **workspace** is the account space that owns and pays for resources. An **environment** is a named namespace inside it. A **Secret** is a named set of private key/value pairs that Modal can inject into a worker. Keep these three destinations straight.

| Where | What belongs there | Who uses it |
|---|---|---|
| Local Modal authentication profile | Modal credentials stored by its CLI under a local name such as `reader-lab` | Your terminal selects this profile to contact a workspace. |
| Reader JSON in `.local/` | Names, paths, model/task settings and budget bounds | The planner fingerprints these values. The remote application receives the configuration. Keep tokens out of this file and its copies in receipts. |
| Named Modal Secret | Two private values under the exact keys `HF_TOKEN` and `WANDB_API_KEY` | Modal injects them into the remote preparation, preflight and GPU workers. A local W&B login or a local `.env` file does not populate the Secret. [Worker bindings](../../reader_app.py) |

## 1. Select a Modal workspace and environment

In the Modal browser dashboard, sign in and select the workspace that will own the resources and charges. Use an existing environment such as the default `main`. Check your permission to create resources there, your ability to fund this allocation and GPU access. Modal requires a valid payment method for GPU use. H100 capacity in your workspace is only known at execution. [Workspaces](https://modal.com/docs/guide/workspaces) · [Environments](https://modal.com/docs/guide/environments) · [GPU requirements](https://modal.com/docs/guide/gpu)

**Check name compatibility before creating anything.** Every `modal.*` name, the W&B entity and project, and `experiment` must match `[a-z0-9][a-z0-9-]{0,47}`. Start with a lowercase ASCII letter or digit, use only lowercase letters, digits and hyphens, and stay within 48 characters. The validator also rejects the prefixes `cs329z`, `agl-explore`, `agl-matched` and the exact historical name `agent-lightning-credentials`. App, registry, Volume and Secret need four distinct names.

A real provider identifier can be valid there and still fail here (for example `my_team` or `ResearchLab`). Copy existing identifiers exactly. If one is incompatible, use a compatible namespace you actually own or seek a reviewed validator change. Changing spelling only in the JSON points at a different identity. [Name and path checks](../../experiment/reader_contract.py)

Choose a local profile label. For a **new** label, run the following and complete the browser flow for the intended workspace. To reuse an existing profile, export its actual name and skip `token new`.

```bash
export MODAL_PROFILE=reader-lab
.venv/bin/modal token new --profile "$MODAL_PROFILE"
```

Check the effective context in that terminal. The last two commands contact Modal and read metadata.

```bash
.venv/bin/modal profile current
.venv/bin/modal token info
.venv/bin/modal environment list
```

Record these names for the JSON you will create in Unit 3. Copy the local label into `modal.profile`, the **Workspace name** from `token info` into `modal.workspace`, and a listed environment name into `modal.environment`. Token info also displays IDs, so keep its output private.

Environment credentials such as `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` take precedence over stored profile values. Selecting a profile alone cannot switch an overriding credential pair. If the workspace differs, use a shell without unintended credential overrides (including Modal OAuth variables if configured), select the profile again and recheck the workspace before proceeding. You can diagnose this without printing credential values. [Modal configuration precedence](https://modal.com/docs/sdk/py/latest/config)

## 2. Obtain Hugging Face access to the pinned model

Sign in as the person whose token the worker will use. Open the model page, review its terms, request access and wait for approval if needed. Gated access belongs to the individual HF account. In **Settings → Access Tokens**, create a read token or a fine-grained token permitted to download this gated repository. Use it as `HF_TOKEN` in step 4. Downloading weights for Modal requires repository access. Inference runs on Modal. [Llama model and access form](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) · [Gated access](https://huggingface.co/docs/hub/en/models-gated) · [Token settings](https://huggingface.co/settings/tokens) · [Token scopes](https://huggingface.co/docs/hub/en/security-tokens)

## 3. Select a W&B project and create a W&B API key

Sign in to multi-tenant W&B through CoreWeave Forge. Open the project your team will use. To create one, open the global navigation, select **Projects → View all → Create new project**, choose the owning team, a compatible name and visibility, then create it. From its URL, `https://forge.coreweave.com/wandb/ENTITY/PROJECT`, copy the two path segments into `wandb.entity` and `wandb.project`. The project must already exist when CPU preflight lists readable projects. [Forge navigation and URLs](https://docs.coreweave.com/forge-whats-moved) · [Projects](https://docs.coreweave.com/products/wandb/track/project-page)

Use an identity that can read the project and create, log to and finish runs there. In the Forge account selector, open the intended organization's settings and its **API Keys** tab to create a key. Personal keys, where permitted, are under **User settings → API keys**. Copy the full key, including its prefix, when it is shown. Use this W&B-compatible key as `WANDB_API_KEY` in step 4. The existing `wandb` SDK and API endpoint still work with Forge. Leave the SDK and endpoint settings as supplied. Preflight tests readability. Each execution stage needs to write and finish its run. [API key management](https://docs.coreweave.com/products/wandb/platform/hosting/iam/api-keys) · [Preflight implementation](../../experiment/reader_preflight.py)

## 4. Create the Secret in the exact Modal environment

In the Modal dashboard, switch to the workspace and environment from step 1. Open **Secrets**, create a custom Secret with a permitted name (for example `reader-lab-credentials`), and add **both** `HF_TOKEN` and `WANDB_API_KEY` with their respective private values. You can reuse an existing compatible Secret you own if it already supplies the intended access. Save it and put only its name in `modal.secret`. The earlier operator instructions refer to the protected `agent-lightning-credentials` Secret. Leave that historical resource alone. [Modal Secrets](https://modal.com/docs/guide/secrets)

List Secret metadata in the selected environment (replace `main` if needed). Look for your exact name. This confirms visibility there. The remote workers will exercise the values.

```bash
.venv/bin/modal secret list --env main
```

**Ready to fill in the profile** when the CLI reports the intended workspace, your Secret is visible in its environment, the token owner has model access and you know the existing W&B entity and project. For example, a project URL ending in `my-wandb-team/agent-rl-lab` supplies those two names. If a name is missing, check the selected account and environment before proceeding. Only later preflight and execution exercise the workers' read and write permissions.

[Previous: Set up your workspace and preview the run](01-local-workspace.md) · [Optional practice](02-practice-plan.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Describe your run and set a budget](04-profile-and-allocation.md)
