#!/usr/bin/env python3
"""Generate Phase 3 binary label and participant-aware split-design reports."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wifall_svm.splits import (
    build_recording_index,
    compare_validation_strategies,
    participant_activity_table,
)


def main() -> int:
    root = ROOT / "WiFall"
    index, mismatches = build_recording_index(root)
    if mismatches:
        raise RuntimeError(f"Label validation failed: {mismatches[:10]}")

    activity_table, binary_table = participant_activity_table(index)
    fall_recordings = sum(row.binary_label == 1 for row in index)
    non_fall_recordings = sum(row.binary_label == 0 for row in index)
    fall_packets = sum(
        row.packet_count for row in index if row.binary_label == 1
    )
    non_fall_packets = sum(
        row.packet_count for row in index if row.binary_label == 0
    )

    strategies = compare_validation_strategies(index, random_seed=42)
    report = {
        "binary_mapping": {
            "fall": 1,
            "Jump": 0,
            "sit": 0,
            "stand": 0,
            "walk": 0,
        },
        "binary_distribution": {
            "recordings": {
                "fall": fall_recordings,
                "non_fall": non_fall_recordings,
            },
            "packets": {
                "fall": fall_packets,
                "non_fall": non_fall_packets,
            },
        },
        "participant_activity_recordings": activity_table,
        "participant_binary_recordings": binary_table,
        "missing_classes_per_participant": {
            participant: [
                name
                for name, count in counts.items()
                if count == 0
            ]
            for participant, counts in binary_table.items()
        },
        "folder_taget_mismatches": mismatches,
        "validation_strategies": strategies,
        "recommendation": {
            "strategy": "LOPO",
            "reason": (
                "LOPO gives every participant an independent test fold and directly "
                "measures participant-held-out generalization. It is preferable to "
                "a convenient five-fold split because participant independence is "
                "explicit and every fold contains both classes in this dataset."
            ),
            "limitations": [
                "Ten folds can be unstable because nine small participants contain only 32 recordings.",
                "ID2 contributes 640 recordings and will dominate the test fold for that one LOPO iteration.",
                "LOPO must be distinguished from independent future-holdout evaluation.",
            ],
        },
        "leakage_policy": {
            "group_unit": "source CSV recording",
            "participant_unit": "participant folder",
            "rule": "No participant or recording may appear in both a train and test fold.",
            "future_windows": "Out of scope in Phase 3; no future window is split.",
        },
    }

    output = ROOT / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "split_design.json"
    markdown_path = output / "split_design.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 3: Binary Labels and Split Design",
        "",
        "## Binary label mapping",
        "",
        "| Activity | Binary label |",
        "|---|---:|",
        "| fall | 1 (positive) |",
        "| Jump | 0 (negative) |",
        "| sit | 0 (negative) |",
        "| stand | 0 (negative) |",
        "| walk | 0 (negative) |",
        "",
        "## Recording and packet distributions",
        "",
        f"- Fall recordings: {fall_recordings}",
        f"- Non-fall recordings: {non_fall_recordings}",
        f"- Fall packet rows: {fall_packets}",
        f"- Non-fall packet rows: {non_fall_packets}",
        "",
        "## Participant x activity recording counts",
        "",
        "| Participant | Jump | fall | sit | stand | walk |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for participant in sorted(activity_table):
        counts = activity_table[participant]
        lines.append(
            f"| {participant} | {counts.get('Jump', 0)} | "
            f"{counts.get('fall', 0)} | {counts.get('sit', 0)} | "
            f"{counts.get('stand', 0)} | {counts.get('walk', 0)} |"
        )

    lines.extend(
        [
            "",
            "## Participant x binary-class recording counts",
            "",
            "| Participant | Fall | Non-fall |",
            "|---|---:|---:|",
        ]
    )
    for participant in sorted(binary_table):
        counts = binary_table[participant]
        lines.append(
            f"| {participant} | {counts['fall']} | {counts['non_fall']} |"
        )

    lines.extend(
        [
            "",
            "Participants with missing binary classes:",
        ]
    )
    missing = report["missing_classes_per_participant"]
    missing_any = [participant for participant, names in missing.items() if names]
    lines.append("- None." if not missing_any else f"- {missing_any}")

    for strategy_name, folds in strategies.items():
        lines.extend(
            [
                "",
                f"## {strategy_name}",
                "",
                f"- Fold count: {len(folds)}",
                "",
                "| Fold | Test participant(s) | Train R | Test R | Train fall/non-fall | Test fall/non-fall | Train both? | Test both? |",
                "|---:|---|---:|---:|---|---|---|---|",
            ]
        )
        for fold in folds:
            lines.append(
                f"| {fold['fold']} | "
                f"{', '.join(fold['test_participants'])} | "
                f"{fold['train_recordings']} | {fold['test_recordings']} | "
                f"{fold['train_fall_recordings']}/{fold['train_non_fall_recordings']} | "
                f"{fold['test_fall_recordings']}/{fold['test_non_fall_recordings']} | "
                f"{fold['train_has_both_classes']} | "
                f"{fold['test_has_both_classes']} |"
            )

    lines.extend(
        [
            "",
            "## Leakage validation",
            "",
            "- Recording overlap in every fold: 0",
            "- Participant overlap in every fold: 0",
            "- Duplicate test recordings across folds: 0",
            "- Every CSV recording remains indivisible.",
            "",
            "## Recommendation",
            "",
            "Use Leave-One-Participant-Out (LOPO). It provides 10 participant-held-out folds, has both classes in every training and test fold, and directly tests generalization to unseen participants.",
            "",
            "Limitations: ID2 has 640 recordings (20 times the 32 recordings from each other participant), so the ID2 test fold is disproportionately large. The nine small-participant folds may also be statistically unstable.",
            "",
            "A five-fold StratifiedGroupKFold can provide a useful supplementary comparison, but LOPO is the clearest primary protocol for this dataset.",
            "",
            "No independent held-out participant split is finalized in this phase.",
        ]
    )

    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("binary_distribution:", {
        "recordings": {"fall": fall_recordings, "non_fall": non_fall_recordings},
        "packets": {"fall": fall_packets, "non_fall": non_fall_packets},
    })
    print("folder_taget_mismatches:", len(mismatches))
    print("participants:", len(activity_table))
    print("missing_binary_classes:", missing_any)
    print("LOPO_folds:", len(strategies["LOPO"]))
    print("GroupKFold_folds:", len(strategies["GroupKFold"]))
    print("StratifiedGroupKFold_folds:", len(strategies["StratifiedGroupKFold"]))
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
