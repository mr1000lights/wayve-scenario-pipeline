import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

with open(os.path.join(OUTPUTS_DIR, "coverage_report.json")) as f:
    coverage = json.load(f)

# --- Chart 1: maneuver time coverage (log scale to show the long tail) ---
maneuvers = coverage["maneuver_time_coverage_seconds_and_pct"]
labels = list(maneuvers.keys())
pcts = [maneuvers[l]["pct_of_dataset"] for l in labels]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].bar(labels, pcts, color="#2E74B5")
axes[0].set_yscale("log")
axes[0].set_ylabel("% of dataset time (log scale)")
axes[0].set_title("Scenario Diversity: Time-in-Maneuver Coverage\n(real nuScenes CAN bus signals)")
axes[0].tick_params(axis="x", rotation=35)

# --- Chart 2: data quality outcome - clean vs flagged scenes ---
clean = coverage["clean_scenes_available_for_training"]
flagged = coverage["flagged_scenes_excluded_or_needing_review"]
axes[1].bar(["Clean\n(ready for training)", "Flagged\n(quality issues found)"],
            [clean, flagged], color=["#2E7D32", "#C00000"])
axes[1].set_ylabel("Number of scenes")
axes[1].set_title("Data Quality Outcome:\nReal Sensor Log Issues Found")
for i, v in enumerate([clean, flagged]):
    axes[1].text(i, v + 0.05, str(v), ha="center", fontweight="bold")
axes[1].set_ylim(0, max(clean, flagged) + 1)

plt.tight_layout()
out_path = os.path.join(OUTPUTS_DIR, "scenario_coverage_and_quality_impact.png")
plt.savefig(out_path, dpi=150)
print(f"Saved chart to {out_path}")
