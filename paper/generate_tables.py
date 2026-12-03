"""Generate publication-ready LaTeX booktabs tables from ProtoDhoni experiment JSON reports.

Usage:
    python paper/generate_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
TAB_DIR = WORK / "paper_assets" / "tables"


def pct(x: float | None) -> str:
    return f"{x * 100:.2f}\\%" if x is not None else "--"


def write_table1_audit() -> None:
    audit = json.loads((WORK / "baad_audit_report.json").read_text())
    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Summary of undocumented anomalies resolved in \\texttt{BAAD-Clean}.}",
            "\\label{tab:baad_audit}",
            "\\begin{tabular}{lr}",
            "\\toprule",
            "Audit Metric & Value \\\\",
            "\\midrule",
            f"Abusive clips in \\texttt{{BAAD.zip}} (vs. extracted folder) & {audit['zip_abusive_clips']:,} ({audit['extracted_abusive_clips']:,}) \\\\",
            f"Missing extracted clips recovered & {audit['missing_from_extracted_count']} \\\\",
            f"Raw abusive folders $\\rightarrow$ unique normalized slang classes & {audit['raw_abusive_folders_count']} $\\rightarrow$ {audit['unique_abusive_labels_count']} \\\\",
            f"Duplicate close-word subtree excluded & 41 folders (824 clips) \\\\",
            f"Cross-set overlap removed (\\texttt{{bolod}}) & {audit['close_word_dropped_clip_count']} clips \\\\",
            f"Clean close non-abusive classes / clips & {audit['unique_clean_close_labels_count']} / {audit['clean_close_clips']:,} \\\\",
            f"Disjoint speakers (abusive \\texttt{{a*}} / close \\texttt{{c*}}) & {audit['abusive_speakers_count']} / {audit['close_speakers_count']} \\\\",
            f"Normalized target sample rate (mono) & {audit['target_sample_rate']:,} Hz \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (TAB_DIR / "table1_baad_audit.tex").write_text(tex, encoding="utf-8")


def write_table2_baselines() -> None:
    rows_spec = [
        ("MFCC + XGBoost", WORK / "baselines_t2_f0" / "mfcc_xgb" / "metrics.json"),
        ("DS-CNN", WORK / "baselines_t2_f0" / "dscnn" / "metrics.json"),
        ("MatchboxNet", WORK / "baselines_t2_f0" / "matchboxnet" / "metrics.json"),
        ("BC-ResNet-4", WORK / "baselines_t2_f0" / "bcresnet" / "metrics.json"),
        ("ResNet-18 (2D)", WORK / "baselines_t2_f0" / "resnet18" / "metrics.json"),
        ("Whisper-small (Adapter)", WORK / "baselines_t2_f0" / "whisper_small" / "metrics.json"),
        ("Meta MMS-300M (Adapter)", WORK / "baselines_t2_f0" / "mms_300m" / "metrics.json"),
        ("\\textbf{ProtoDhoni (Ours)}", WORK / "cv_t2" / "fold_0" / "metrics.json"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 (Fold 0) comparison against compact and SSL baselines on seen slang, close-word rejection, and unseen root-sharing slang.}",
        "\\label{tab:baselines_f0}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Model & Params & Seen Acc & Macro-F1 & Close Reject & Binary AUROC & Unseen Related \\\\",
        "\\midrule",
    ]
    for name, path in rows_spec:
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        params = "--" if m["n_params"] == 0 else f"{m['n_params']:,}"
        auroc = m.get("binary_auroc_combined", m.get("binary_auroc"))
        lines.append(
            f"{name} & {params} & {pct(m['closed_seen_word_accuracy'])} & {m['closed_seen_macro_f1']:.4f} & "
            f"{pct(m['close_word_rejection_rate'])} & {auroc:.4f} & {pct(m.get('unseen_related_flagged_recall'))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (TAB_DIR / "table2_baselines_fold0.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table3_ablations() -> None:
    variants = [
        ("\\textbf{Full MIL ProtoDhoni (Ours)}", "full_mil"),
        ("w/ Fixed Log-Mel Frontend", "logmel"),
        ("w/o Close-Word Repulsion", "no_repulsion"),
        ("w/o Sub-Word Root Prototypes", "no_roots"),
        ("w/o Weibull EVT Calibration", "no_evt"),
        ("+ SSL Distillation (Teacher Logits)", "distill_ssl"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Track 2 (Fold 0) component ablation study demonstrating the necessity of each mathematical module.}",
        "\\label{tab:ablations_f0}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Variant & Seen Acc & Tri-State Seen Rec & Close Reject & AUROC & Unseen Related (Suspected) \\\\",
        "\\midrule",
    ]
    for label, folder in variants:
        mpath = WORK / "ablations_t2_f0" / folder / "metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text())
        unseen_str = f"{pct(m['unseen_related_flagged_recall'])} ({pct(m['unseen_related_suspected_rate'])})"
        lines.append(
            f"{label} & {pct(m['closed_seen_word_accuracy'])} & {pct(m['tristate_seen_abusive_recall'])} & "
            f"{pct(m['close_word_rejection_rate'])} & {m['binary_auroc_combined']:.4f} & {unseen_str} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (TAB_DIR / "table3_ablations_fold0.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table4_cv5() -> None:
    cv = json.loads((WORK / "cv_t2" / "summary_5fold.json").read_text())
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Stratified speaker-disjoint 5-fold cross-validation results for \\textbf{ProtoDhoni} (Track 2).}",
        "\\label{tab:cv5_track2}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Fold & Seen Acc & Macro-F1 & Tri-State Seen Rec & Close Reject & AUROC & Unseen Related \\\\",
        "\\midrule",
    ]
    for fold_dict in cv["per_fold"]:
        lines.append(
            f"Fold {fold_dict['fold']} & {pct(fold_dict['closed_seen_word_accuracy'])} & {fold_dict['closed_seen_macro_f1']:.4f} & "
            f"{pct(fold_dict['tristate_seen_abusive_recall'])} & {pct(fold_dict['close_word_rejection_rate'])} & "
            f"{fold_dict['binary_auroc_combined']:.4f} & {pct(fold_dict['unseen_related_flagged_recall'])} \\\\"
        )
    lines.append("\\midrule")
    agg = cv["mean_std"]
    def fmt_ms(key: str, is_pct: bool = True) -> str:
        mu, sd = agg[key]["mean"], agg[key]["std"]
        if is_pct:
            return f"{mu * 100:.2f} $\\pm$ {sd * 100:.2f}\\%"
        return f"{mu:.4f} $\\pm$ {sd:.4f}"

    lines.append(
        f"\\textbf{{Mean $\\pm$ Std}} & {fmt_ms('closed_seen_word_accuracy')} & {fmt_ms('closed_seen_macro_f1', False)} & "
        f"{fmt_ms('tristate_seen_abusive_recall')} & {fmt_ms('close_word_rejection_rate')} & "
        f"{fmt_ms('binary_auroc_combined', False)} & {fmt_ms('unseen_related_flagged_recall')} \\\\"
    )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (TAB_DIR / "table4_5fold_cv_track2.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table5_cv5_track1() -> None:
    cv_path = WORK / "cv_t1" / "summary_5fold.json"
    if not cv_path.exists():
        return
    cv = json.loads(cv_path.read_text())
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Stratified speaker-disjoint 5-fold cross-validation results for \\textbf{ProtoDhoni} on Track~1 (all 112 normalized Bangla abusive classes + 40 close words).}",
        "\\label{tab:cv5_track1}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Fold & 112-Class Acc & Macro-F1 & Tri-State Exact & Tri-State Rec & Close Reject & AUROC \\\\",
        "\\midrule",
    ]
    for fold_dict in cv["per_fold"]:
        lines.append(
            f"Fold {fold_dict['fold']} & {pct(fold_dict['all_trained_word_accuracy'])} & {fold_dict['all_trained_macro_f1']:.4f} & "
            f"{pct(fold_dict['all_trained_tristate_exact_acc'])} & {pct(fold_dict['all_trained_tristate_abusive_recall'])} & "
            f"{pct(fold_dict['close_word_rejection_rate'])} & {fold_dict['binary_auroc_combined']:.4f} \\\\"
        )
    lines.append("\\midrule")
    agg = cv["mean_std"]

    def fmt_ms(key: str, is_pct: bool = True) -> str:
        mu, sd = agg[key]["mean"], agg[key]["std"]
        if is_pct:
            return f"{mu * 100:.2f} $\\pm$ {sd * 100:.2f}\\%"
        return f"{mu:.4f} $\\pm$ {sd:.4f}"

    lines.append(
        f"\\textbf{{Mean $\\pm$ Std}} & {fmt_ms('all_trained_word_accuracy')} & {fmt_ms('all_trained_macro_f1', False)} & "
        f"{fmt_ms('all_trained_tristate_exact_acc')} & {fmt_ms('all_trained_tristate_abusive_recall')} & "
        f"{fmt_ms('close_word_rejection_rate')} & {fmt_ms('binary_auroc_combined', False)} \\\\"
    )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (TAB_DIR / "table5_5fold_cv_track1.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table6_mitigation() -> None:
    mit_path = WORK / "analysis" / "mitigation_report.json"
    if not mit_path.exists():
        return
    rep = json.loads(mit_path.read_text())
    b_baad = rep["baad_fold0"]["baseline_gabor"]
    h_baad = rep["baad_fold0"]["hardened_gabor"]
    b_snr = {str(pt["snr_db"]): pt for pt in rep["snr_curves"]["gabor_full_mil"]}
    h_snr = {str(pt["snr_db"]): pt for pt in rep["snr_curves"]["gabor_hardened"]}
    b_fl = rep["heldout_fleurs_50"]["baseline_gabor"]
    h_fl = rep["heldout_fleurs_50"]["hardened_gabor"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Section~VI-E mitigation study: effect of open-speech negative regularization (80 train / 20 val FLEURS clips) and multi-SNR augmentation (3--30~dB) on Track~2 Fold~0, severe noise, and 50 strictly held-out continuous FLEURS-bn sentences.}",
        "\\label{tab:mitigation}",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Evaluation Metric & Baseline ProtoDhoni & Hardened ProtoDhoni \\\\",
        "\\midrule",
        f"BAAD Fold~0 Seen Word Accuracy & {pct(b_baad['closed_seen_word_accuracy'])} & {pct(h_baad['closed_seen_word_accuracy'])} \\\\",
        f"BAAD Fold~0 Close-Word Rejection & {pct(b_baad['close_word_rejection_rate'])} & {pct(h_baad['close_word_rejection_rate'])} \\\\",
        f"BAAD Fold~0 Unseen Root-Sharing Recall & {pct(b_baad['unseen_related_flagged_recall'])} & {pct(h_baad['unseen_related_flagged_recall'])} \\\\",
        "\\midrule",
        f"SNR 5~dB Seen Word Accuracy & {pct(b_snr['5.0']['closed_seen_word_accuracy'])} & {pct(h_snr['5.0']['closed_seen_word_accuracy'])} \\\\",
        f"SNR 0~dB Seen Word Accuracy & {pct(b_snr['0.0']['closed_seen_word_accuracy'])} & {pct(h_snr['0.0']['closed_seen_word_accuracy'])} \\\\",
        "\\midrule",
        f"Held-Out FLEURS-50 Clip Rejection Rate & {pct(b_fl['clip_level_rejection_rate'])} & {pct(h_fl['clip_level_rejection_rate'])} \\\\",
        f"Held-Out FLEURS-50 Stream \\texttt{{ABUSIVE}} Events (FAPM) & {b_fl['stream_event_types']['ABUSIVE']} ({b_fl['abusive_fapm']:.2f}) & {h_fl['stream_event_types']['ABUSIVE']} ({h_fl['abusive_fapm']:.2f}) \\\\",
        f"Held-Out FLEURS-50 Stream \\texttt{{SUSPECTED\\_UNSEEN}} Events (FAPM) & {b_fl['stream_event_types']['SUSPECTED_UNSEEN']} ({b_fl['suspected_fapm']:.2f}) & {h_fl['stream_event_types']['SUSPECTED_UNSEEN']} ({h_fl['suspected_fapm']:.2f}) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    (TAB_DIR / "table6_mitigation.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    write_table1_audit()
    write_table2_baselines()
    write_table3_ablations()
    write_table4_cv5()
    write_table5_cv5_track1()
    write_table6_mitigation()
    print(f"Generated LaTeX tables in {TAB_DIR}")


if __name__ == "__main__":
    main()
