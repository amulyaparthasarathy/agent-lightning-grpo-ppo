<a name="workshop-3--configure-modal-hugging-face-and-wb"></a>

# Connect your Modal, Hugging Face and W&B accounts

**[Run on Modal](../READER_TRAINING.md)** · Unit 2 of 8 · Next · [Describe your run and set a budget](04-profile-and-allocation.md)

If you can open the model in your browser, can a computer on Modal download it?

You'll identify the workspace that pays for the run, give remote workers access to the model and choose where to watch their progress. You'll leave with six names for Unit 3.

| Time | Cost | Accounts |
|---|---|---|
| Setup time varies. Allow extra time for model approval. | No billable workers start here | Modal, Hugging Face and W&B |

**Before you begin** · Use a browser and the Bash terminal at the repository root from [Unit 1](01-local-workspace.md). Keep your session folder. You can skip optional practice.

## How the accounts work together

Your **Modal CLI profile** is a local label for the credentials your terminal uses to contact Modal. The **workspace** owns resources and charges. An **environment** separates resources within that workspace.

Your **reader profile** is a JSON file you'll edit in Unit 3. It tells the lab which names to use. A **Secret** stores private values in the chosen environment for Modal to supply to workers.

```mermaid
flowchart TD
    C["Local Modal CLI profile"] -->|Authenticates to| W["Modal workspace"]
    W --> E["Chosen environment"]
    E --> S["Named Secret"]
    S -->|Keys| P["CPU preparation<br/>and preflight"]
    S -->|Keys| G["GPU stage workers"]
    P -->|Model access| H["Hugging Face"]
    P --->|Read project| B["W&B"]
    G --->|Log runs| B
    H ~~~ B
```

Hugging Face hosts the model files. Modal runs the model. Weights & Biases (W&B) records metrics you can inspect during the run. The CPU supervisor schedules GPU stages separately. It does not receive this Secret.

> Store the values of `HF_TOKEN` and `WANDB_API_KEY` only in the named Modal Secret. Paste each directly into its field in the dashboard. Keep values out of JSON, local files, commands, output, screenshots, logs and handoffs. A local login cannot populate a remote Secret.

### Check names before creating anything

Every `modal.*` name, `wandb.entity`, `wandb.project` and `experiment` must match `[a-z0-9][a-z0-9-]{0,47}`. Use 1 to 48 lowercase ASCII letters, digits or hyphens. Start with a letter or digit.

The [validator](../../experiment/reader_contract.py) rejects names starting with `cs329z`, `agl-explore` or `agl-matched` and the exact name `agent-lightning-credentials`. The app, registry, Volume and Secret need four distinct names.

Copy provider identifiers exactly. If a team name contains an underscore or capital letter, choose a compatible team you can use or ask for help. Editing the spelling in JSON changes the destination.

### Your six-name worksheet

Use these fictitious examples as a guide. Record your own six names as you work. The first column gives the exact field in Unit 3.

| JSON field and example | Where to look and what it selects |
|---|---|
| `modal.profile`<br>`reader-lab` | `profile current` gives the local login label. |
| `modal.workspace`<br>`my-modal-workspace` | `token info` gives the resource owner. |
| `modal.environment`<br>`main` | `environment list` shows where resources can live. |
| `modal.secret`<br>`reader-lab-credentials` | The name in **Secrets** selects the keys for workers. |
| `wandb.entity`<br>`my-wandb-team` | First name after `/wandb/` in the project URL identifies the owner. |
| `wandb.project`<br>`agent-rl-lab` | Next name selects the project for metrics. |

## 1. Select a Modal workspace and environment

In the [Modal dashboard](https://modal.com/apps), select your [workspace](https://modal.com/docs/guide/workspaces) and an existing [environment](https://modal.com/docs/guide/environments). Confirm you can create resources there. [GPU use](https://modal.com/docs/guide/gpu) requires a valid payment method. H100 availability can change.

Choose **one** path. Replace `reader-lab` with your label.

**New CLI profile** · Use an unused label. Complete the browser flow for the intended workspace. The CLI saves the token locally. `--no-activate` preserves an existing default profile.

```bash
.venv/bin/modal token new --profile reader-lab --no-activate &&
    export MODAL_PROFILE=reader-lab
```

**Existing CLI profile** · Reuse your saved login in this shell.

```bash
export MODAL_PROFILE=reader-lab
```

**Check either choice.** The first command shows the local selection. The other two contact Modal. Keep the output private because it includes identifiers.

```bash
.venv/bin/modal profile current
.venv/bin/modal token info
.venv/bin/modal environment list
```

Expect your label, the intended `Workspace` name before the ID in parentheses and a row for your chosen environment. Record the first three names.

Set the environment explicitly for Step 4, replacing `main` if needed.

```bash
reader_env=main
```

**Wrong workspace or login error?** Stop here. `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` can override stored settings. Injected `MODAL_OAUTH_*` credentials can conflict with token authentication. Use a shell without unintended overrides, select the saved profile again and recheck the workspace. Never print credential values. [Modal configuration](https://modal.com/docs/sdk/py/latest/config)

**New terminal?** [Restore the session](09-recover-and-retain.md#restore-the-local-session). Recovery selects a Modal profile only after validating a funded preparation plan with a non-template label. Practice, a draft, a template label or a failed restore leaves `MODAL_PROFILE` unchanged. After a successful restore without a selection, explicitly select your verified profile before going online. In every case compare the profile, workspace and environment to your worksheet, check credential overrides and set `reader_env` again.

## 2. Obtain Hugging Face access to the pinned model

Sign in to Hugging Face and open [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct). Review the terms, request access and wait until **your individual account** has approval. [Gated models](https://huggingface.co/docs/hub/en/models-gated) require this even when a teammate has access.

Open [Settings → Access Tokens](https://huggingface.co/settings/tokens). Once the `HF_TOKEN` field is open in Step 4, create a [fine-grained token](https://huggingface.co/docs/hub/en/security-tokens) with read access to this repository and paste it there.

## 3. Select a W&B project and create a W&B API key

Open W&B in [CoreWeave Forge](https://docs.coreweave.com/forge-whats-moved). Choose a project you can read and where you can create runs, log metrics and finish runs.

To [create a project](https://docs.coreweave.com/products/wandb/track/project-page), open global navigation, choose **Projects → View all → Create new project**, select the owning team, name and visibility, then create it.

Open the project. For `https://forge.coreweave.com/wandb/my-wandb-team/agent-rl-lab`, record `my-wandb-team` and `agent-rl-lab`. The project must exist before [CPU preflight](../../experiment/reader_preflight.py).

Use the account selector at upper right to open the correct organization's **API Keys** tab. Where permitted, personal keys are under **User settings → API keys**. When ready in Step 4, [create the key](https://docs.coreweave.com/products/wandb/platform/hosting/iam/api-keys) and copy it in full, including its prefix. Keep the lab's SDK settings.

## 4. Create the Secret in the exact Modal environment

Return to your Modal workspace. Select the environment matching `reader_env`.

Open [Secrets](https://modal.com/docs/guide/secrets) and create a custom Secret such as `reader-lab-credentials`. Add `HF_TOKEN` from Step 2 and `WANDB_API_KEY` from Step 3. Save it.

You can instead reuse a Secret you control there with both keys and the intended access.

```bash
.venv/bin/modal secret list --env "$reader_env"
```

Find the exact Secret name and record it. If missing, check the workspace, environment and permissions before creating anything else.

## Check your work

- [ ] The CLI label and authenticated workspace match the worksheet.
- [ ] The selected environment lists your Secret.
- [ ] The Hugging Face token owner has model approval.
- [ ] The existing project URL confirms both W&B names.

You've selected the accounts and destinations. Listing a Secret confirms visibility in that environment. How will you know the [workers](../../reader_app.py) can use it?

| When | What you can verify |
|---|---|
| Unit 4 setup | The client checks the workspace and asks Modal to verify both required key names. |
| Unit 4 preparation | The CPU worker downloads and checks the pinned model. |
| Unit 5 preflight | A CPU worker reads model metadata and finds the project. |
| Unit 6 execution | GPU stages log metrics and finish W&B runs. Check hosted history separately for delivery. |

Keep your six names and your Unit 1 session folder for Unit 3.

[Previous · Set up your workspace and preview the run](01-local-workspace.md) · [Optional practice](02-practice-plan.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Describe your run and set a budget](04-profile-and-allocation.md)
