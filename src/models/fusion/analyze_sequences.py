import pandas as pd

PATH = "experiments/fusion/oof_predictions.csv"
THRESHOLD = 0.5

df = pd.read_csv(PATH)

df["pred_B"] = df["prob_B"] >= THRESHOLD
df["pred_C"] = df["prob_C"] >= THRESHOLD

# ============================================================
# FALL SEQUENCES
# ============================================================

falls = df[df["class"] == "fall"].copy()

rows = []

for sequence, group in falls.groupby("sequence_name"):
    pre = group[group["posture_label"] == -1]
    transition = group[group["posture_label"] == 0]
    post = group[group["posture_label"] == 1]

    rows.append({
        "sequence": sequence,
        "pre_B_FP": pre["pred_B"].sum(),
        "pre_C_FP": pre["pred_C"].sum(),
        "transition_B_detected": transition["pred_B"].sum(),
        "transition_C_detected": transition["pred_C"].sum(),
        "transition_total": len(transition),
        "post_B_missed": (~post["pred_B"]).sum(),
        "post_C_missed": (~post["pred_C"]).sum(),
    })

fall_results = pd.DataFrame(rows)

fall_results["transition_change_C_vs_B"] = (
    fall_results["transition_C_detected"]
    - fall_results["transition_B_detected"]
)

fall_results["pre_FP_change_C_vs_B"] = (
    fall_results["pre_C_FP"]
    - fall_results["pre_B_FP"]
)

print("\n=== FALL SEQUENCES: TRANSITION DETECTION ===")

print(
    fall_results.sort_values(
        "transition_change_C_vs_B"
    ).to_string(index=False)
)

print("\n=== FALL SEQUENCES: PRE-FALL FALSE ALARMS ===")

print(
    fall_results[
        (fall_results["pre_B_FP"] > 0)
        | (fall_results["pre_C_FP"] > 0)
    ][
        ["sequence", "pre_B_FP", "pre_C_FP"]
    ].to_string(index=False)
)

print("\n=== FALL SEQUENCES: POST-FALL MISSES ===")

print(
    fall_results[
        (fall_results["post_B_missed"] > 0)
        | (fall_results["post_C_missed"] > 0)
    ][
        ["sequence", "post_B_missed", "post_C_missed"]
    ].to_string(index=False)
)


# ============================================================
# ADL SEQUENCES
# ============================================================

adls = df[df["class"] == "adl"].copy()

adl_results = (
    adls.groupby("sequence_name")
    .agg(
        total=("pred_B", "size"),
        B_false_positives=("pred_B", "sum"),
        C_false_positives=("pred_C", "sum"),
    )
    .reset_index()
    .rename(columns={"sequence_name": "sequence"})
)

adl_results["change_C_vs_B"] = (
    adl_results["C_false_positives"]
    - adl_results["B_false_positives"]
)

print("\n=== ADL SEQUENCES: FALSE POSITIVES ===")

print(
    adl_results[
        (adl_results["B_false_positives"] > 0)
        | (adl_results["C_false_positives"] > 0)
    ]
    .sort_values("C_false_positives", ascending=False)
    .to_string(index=False)
)

print("\n=== SUMMARY ===")
print("Fall sequences:", len(fall_results))
print("ADL sequences:", len(adl_results))
print("ADL sequences with C false positives:",
      (adl_results["C_false_positives"] > 0).sum())
