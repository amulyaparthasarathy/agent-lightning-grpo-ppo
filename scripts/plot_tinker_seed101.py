"""Plot the three frozen development evaluations and per-update diagnostics from the public evidence."""

import argparse
import json
from pathlib import Path


def plot(source, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    runs = {arm["algorithm"]: arm for arm in json.loads(source.read_text())}
    fig, (scores, groups, critic) = plt.subplots(
        1, 3, figsize=(11, 3.2), layout="constrained"
    )
    colors = {"grpo": "#245078", "ppo-mc": "#a54d27"}
    for name, label in (("grpo", "GRPO"), ("ppo-mc", "PPO-MC")):
        dev = runs[name]["development"]
        scores.plot(
            [v["actor_step"] for v in dev],
            [v["correct"] for v in dev],
            marker="o",
            label=label,
            color=colors[name],
        )
    scores.set(
        title="Development panel",
        ylabel="Correct answers out of 64",
        xticks=[0, 10, 20],
        ylim=(0, 64),
    )
    scores.legend(frameon=False)
    grpo = runs["grpo"]["training"]
    groups.bar(
        [v["actor_step"] for v in grpo],
        [v["mixed_groups"] for v in grpo],
        color=colors["grpo"],
    )
    groups.set(
        title="GRPO reward variation",
        ylabel="Mixed-reward groups out of 8",
        ylim=(0, 8),
    )
    ppo = runs["ppo-mc"]["training"]
    critic.plot(
        [v["actor_step"] for v in ppo],
        [v["critic_mse"] for v in ppo],
        color=colors["ppo-mc"],
        marker=".",
        markersize=4,
    )
    critic.set(title="PPO-MC value estimates", ylabel="Mean squared error")
    critic.set_ylim(bottom=0)
    for ax in (scores, groups, critic):
        ax.set_xlabel("Actor update")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
    scores.set_xticks([0, 10, 20])
    fig.savefig(target, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.evidence, args.output)
