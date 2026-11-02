"""Evidence-only report generation; synthetic runs are visibly watermarked."""
from __future__ import annotations
import csv
from pathlib import Path


def create_report(report, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    synthetic = report["synthetic"]
    prefix = "SYNTHETIC ENGINEERING CHECK — NOT RESEARCH RESULTS" if synthetic else "Observed offline audit results"
    if report.get("analysis_role") == "negative_control":
        prefix = "NEGATIVE CONTROL — " + prefix
    lines = [f"# {prefix}", "", f"Config hash: `{report['config_hash']}`", "",
             "This report is generated from frozen policy replay. It is not a publication-ready manuscript.", "",
             f"Eligible validation/test groups: {report['n_validation']} / {report['n_test']}.", "",
             "## H1", "", f"Validation-selected baseline: **{report['h1']['selected_baseline']}**.", "",
             f"Discovery-rate difference: {report['h1']['primary_difference']:.4f}.",
             f"Paired group-bootstrap 95% CI: {report['h1']['ci']['ci95']}.", "",
             "The interval conditions on the fitted models, fixed variant panels, and recorded runtimes.", "",
             "## H2 (secondary)", "", "| Held-out family | Baseline | Difference | 95% CI |",
             "|---|---|---:|---|"]
    for f, r in report["h2"].items():
        lines.append(f"| {f} | {r['selected_baseline']} | {r['primary_difference']:.4f} | {r['ci']['ci95']} |")
    lines += ["", f"Equal-weight mean: {report['h2_average']['difference']:.4f}; CI {report['h2_average']['ci95']}.", "",
              "## Interpretation boundaries", "",
              "- Failures apply to this fixed model, decoding policy, task distribution and variant panel.",
              "- A confidence interval crossing zero is inconclusive, not proof of absent information.",
              "- Source scanning, training, feature replay, and research panel collection must be costed separately.",
              "- Warm serial runtime comparisons do not establish universal dollar savings.",
              "- The research itself paid for the complete test panel; savings are an offline counterfactual."]
    if synthetic:
        lines += ["", "**All responses, hidden states and runtimes in this report are software fixtures. Do not cite them as experiments.**"]
    lines += ["", "## Diagnostics and complete collection costs", "", "```json"]
    import json
    lines += [json.dumps({"diagnostics": report.get("diagnostics"), "cost_accounting": report.get("cost_accounting"),
                          "training_cost_s": report.get("training_cost_s"),
                          "B0_ablation": report["h1"].get("B0_ablation")}, indent=2), "```", ""]
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    with (directory / "discovery_curves.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["synthetic", "experiment", "policy", "budget_fraction", "mean_discoveries", "mean_rate"])
        for exp, results in [("H1", report["h1"])] + [(f"H2:{f}", r) for f, r in report["h2"].items()]:
            for policy, curve in results["curves"].items():
                for point in curve:
                    writer.writerow([synthetic, exp, policy, point["fraction"], point["mean_discoveries"], point["mean_discovery_rate"]])
    fig, ax = plt.subplots(figsize=(8, 5))
    key_names = {report["h1"]["selected_baseline"], report["h1"]["augmented"], "random", "breadth_first", "peek2"}
    for name, curve in report["h1"]["curves"].items():
        if name in key_names:
            ax.plot([r["fraction"] for r in curve], [r["mean_discoveries"] for r in curve], marker="o", label=name)
    ax.set(xlabel="Fraction of exhaustive warm serial runtime", ylabel="Distinct failed groups found",
           title="Synthetic software fixture — not experimental evidence" if synthetic else "Budgeted metamorphic failure discovery")
    if report.get("analysis_role") == "negative_control":
        ax.set_title("NEGATIVE CONTROL: " + ax.get_title(), fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(directory / "discovery_cost.png", dpi=180)
    fig.savefig(directory / "discovery_cost.pdf")
    plt.close(fig)
    stamp = "Synthetic fixture — not experimental evidence" if synthetic else "Frozen offline audit"
    if report.get("analysis_role") == "negative_control":
        stamp = "NEGATIVE CONTROL — " + stamp
    # Draw interval segments directly: a bootstrap percentile interval need not
    # contain its observed estimate, so asymmetric errorbar distances can be negative.
    comparisons = [("H1 (primary)", report["h1"])] + [(f"H2: {f} (secondary)", r) for f, r in report["h2"].items()]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for y, (name, result) in enumerate(comparisons):
        lo, hi = result["ci"]["ci95"]
        ax.hlines(y, 100*lo, 100*hi, color="#800000", linewidth=2)
        ax.plot(100*result["primary_difference"], y, "o", color="#800000")
    ax.set_yticks(range(len(comparisons)), [name for name, _ in comparisons])
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_xlabel("Discovery-rate improvement (percentage points), paired 95% CI")
    ax.set_title(stamp, fontsize=11)
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(directory / "primary_and_transfer.png", dpi=180)
    fig.savefig(directory / "primary_and_transfer.pdf")
    plt.close(fig)

    costs = report.get("cost_accounting", {})
    cost_values = {"Source scan": costs.get("source_scan_s_all_partitions", 0),
                   "Variant panels": costs.get("exhaustive_variant_s_all_partitions", 0),
                   "All features": costs.get("source_feature_s_all_partitions", 0),
                   "Training": report.get("training_cost_s") or 0,
                   "Startup": costs.get("startup_s", 0)}
    errors = {k:v for k,v in report.get("diagnostics", {}).get("test_variant_error_types", {}).items() if k != "correct"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar(list(errors), list(errors.values()), color="#800000")
    ax1.set(title="Exhaustive test-variant errors", ylabel="Variant count")
    ax2.bar(list(cost_values), list(cost_values.values()), color="#335c81")
    ax2.set(title="Complete research collection and fit costs", ylabel="Seconds")
    for axis in (ax1, ax2):
        axis.tick_params(axis="x", labelrotation=25)
    fig.suptitle(stamp, fontsize=11)
    fig.tight_layout()
    fig.savefig(directory / "errors_and_costs.png", dpi=180)
    fig.savefig(directory / "errors_and_costs.pdf")
    plt.close(fig)
    from collections import Counter
    with (directory / "discovered_errors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["synthetic", "experiment", "policy", "seed", "first_failure_type", "unique_groups"])
        for experiment, result in [("H1", report["h1"])] + [(f"H2:{f}", r) for f, r in report["h2"].items()]:
            for role, key in ((result["selected_baseline"], "primary_baseline"), (result["augmented"], "primary_augmented")):
                for seed, run in zip(result[key]["seeds"], result[key]["runs"]):
                    for error, count in Counter(run.get("discovery_error_types", {}).values()).items():
                        writer.writerow([synthetic, experiment, role, seed, error, count])
    return {"report": str(directory / "report.md"), "figure": str(directory / "discovery_cost.png")}
