"""Compute full publication-grade ML classification metrics directly from each model's verified confusion matrix."""
from pathlib import Path
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "models"


def parse_matrix_from_section(section: str):
    """Extract (labels, numpy int matrix) from either a markdown table or fenced text block."""
    # Case 1: fenced code block with matrix (e.g. Fashion-MNIST, KMNIST, ASL)
    m_code = re.search(r"```(?:text)?\n(.*?)```", section, re.S)
    if m_code:
        lines = [ln.rstrip() for ln in m_code.group(1).splitlines() if ln.strip()]
        # Header has column labels; subsequent rows start with row label followed by integer counts
        # Filter out pure separator/note lines
        data_rows = []
        col_labels = None
        for idx, ln in enumerate(lines):
            toks = ln.split()
            if not toks:
                continue
            if idx == 0 and col_labels is None:
                # First non-empty line in a fenced confusion matrix is always the column header
                if toks[0].lower().startswith(("act", "true", "row", "class", "t\\p", "t/p")):
                    col_labels = toks[1:]
                else:
                    col_labels = toks
                continue
            if len(toks) >= 3 and all(re.fullmatch(r"\d+", t) for t in toks[1:]):
                data_rows.append((toks[0], [int(t) for t in toks[1:]]))
            elif col_labels is None and len(toks) >= 2:
                col_labels = toks[1:] if toks[0].lower().startswith(("act", "true", "row", "class")) else toks
        if data_rows:
            n = len(data_rows)
            # Only accept square matrices
            if all(len(r[1]) == n for r in data_rows):
                labels = [r[0] for r in data_rows]
                if col_labels and len(col_labels) == n:
                    labels = col_labels
                return labels, np.array([r[1] for r in data_rows], dtype=np.int64)

    # Case 2: markdown pipe table (skip summary tables like Precision/Recall tables)
    tables = re.findall(r"((?:^\|.*\|\s*$\n?){3,})", section, re.M)
    for tbl in tables:
        lines = [ln.strip() for ln in tbl.strip().splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        header = [c.strip().strip("*") for c in lines[0].strip("|").split("|")]
        rows = []
        for ln in lines[2:]:
            cells = [c.strip().strip("*") for c in ln.strip("|").split("|")]
            if len(cells) != len(header):
                continue
            # Parse ints (allow commas like 3,234)
            nums = []
            ok = True
            for c in cells[1:]:
                c_clean = c.replace(",", "")
                if re.fullmatch(r"\d+", c_clean):
                    nums.append(int(c_clean))
                else:
                    ok = False
                    break
            if ok and len(nums) >= 2:
                rows.append((cells[0], nums))
        if rows:
            # Handle optional trailing "Total" / "Support" row or column
            if rows[-1][0].lower() in ("total", "sum", "all"):
                rows = rows[:-1]
            col_names = header[1:]
            if col_names and col_names[-1].lower() in ("total", "support", "sum"):
                col_names = col_names[:-1]
                rows = [(lbl, nums[:-1]) for lbl, nums in rows]
            n = len(rows)
            if n >= 2 and all(len(r[1]) == n for r in rows):
                labels = [r[0] for r in rows]
                return labels, np.array([r[1] for r in rows], dtype=np.int64)
    return None, None


def compute_multiclass_mcc(cm: np.ndarray) -> float:
    t = cm.sum(axis=1, dtype=np.float64)
    p = cm.sum(axis=0, dtype=np.float64)
    c = float(np.trace(cm))
    s = float(cm.sum())
    num = c * s - float(np.dot(p, t))
    den1 = s * s - float(np.dot(p, p))
    den2 = s * s - float(np.dot(t, t))
    if den1 <= 0 or den2 <= 0:
        return 0.0
    return num / math.sqrt(den1 * den2)


def compute_kappa(cm: np.ndarray) -> float:
    s = float(cm.sum())
    if s == 0:
        return 0.0
    po = float(np.trace(cm)) / s
    pe = float(np.dot(cm.sum(axis=1), cm.sum(axis=0))) / (s * s)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def format_metrics_block(labels: list[str], cm: np.ndarray) -> str:
    n_classes = cm.shape[0]
    total = int(cm.sum())
    correct = int(np.trace(cm))
    errors = total - correct
    acc = correct / total if total else 0.0
    mcc = compute_multiclass_mcc(cm)
    kappa = compute_kappa(cm)

    supports = cm.sum(axis=1)
    tps = np.diag(cm)
    fps = cm.sum(axis=0) - tps
    fns = supports - tps
    tns = total - (tps + fps + fns)

    precs = np.divide(tps, tps + fps, out=np.zeros_like(tps, dtype=float), where=(tps + fps) > 0)
    recs = np.divide(tps, tps + fns, out=np.zeros_like(tps, dtype=float), where=(tps + fns) > 0)
    specs = np.divide(tns, tns + fps, out=np.zeros_like(tns, dtype=float), where=(tns + fps) > 0)
    f1s = np.divide(2 * precs * recs, precs + recs, out=np.zeros_like(tps, dtype=float), where=(precs + recs) > 0)

    active = supports > 0
    bal_acc = float(recs[active].mean()) if active.any() else 0.0
    macro_p = float(precs[active].mean()) if active.any() else 0.0
    macro_r = bal_acc
    macro_f1 = float(f1s[active].mean()) if active.any() else 0.0
    weighted_f1 = float(np.sum(f1s * supports) / total) if total else 0.0

    lines = ["### Detailed classification metrics", ""]
    if n_classes == 2:
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        fn, tp = int(cm[1, 0]), int(cm[1, 1])
        pos_lbl, neg_lbl = labels[1], labels[0]
        ppv = tp / (tp + fp) if (tp + fp) else 0.0
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        npv = tn / (tn + fn) if (tn + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        f1 = 2 * ppv * tpr / (ppv + tpr) if (ppv + tpr) else 0.0

        lines.append(f"Computed directly from the held-out confusion matrix above (positive class: **{pos_lbl}**, negative class: **{neg_lbl}**).")
        lines.append("")
        lines.append("| Metric | Value | Definition |")
        lines.append("| --- | ---: | --- |")
        lines.append(f"| Test samples (N) | {total:,} | {correct:,} correct, {errors:,} errors ({100 * errors / total:.2f}% error rate) |")
        lines.append(f"| True positives (TP) | {tp:,} | Correctly predicted {pos_lbl} |")
        lines.append(f"| True negatives (TN) | {tn:,} | Correctly predicted {neg_lbl} |")
        lines.append(f"| False positives (FP) | {fp:,} | {neg_lbl} predicted as {pos_lbl} (FPR: {100 * fpr:.2f}%) |")
        lines.append(f"| False negatives (FN) | {fn:,} | {pos_lbl} predicted as {neg_lbl} (FNR: {100 * fnr:.2f}%) |")
        lines.append(f"| Accuracy | {100 * acc:.2f}% | (TP + TN) / N |")
        lines.append(f"| Balanced accuracy | {100 * bal_acc:.2f}% | (Sensitivity + Specificity) / 2 |")
        lines.append(f"| Precision (PPV) | {100 * ppv:.2f}% | TP / (TP + FP) |")
        lines.append(f"| Recall / Sensitivity (TPR) | {100 * tpr:.2f}% | TP / (TP + FN) |")
        lines.append(f"| Specificity (TNR) | {100 * tnr:.2f}% | TN / (TN + FP) |")
        lines.append(f"| Negative predictive value (NPV) | {100 * npv:.2f}% | TN / (TN + FN) |")
        lines.append(f"| F1 score ({pos_lbl}) | {100 * f1:.2f}% | 2 * Precision * Recall / (Precision + Recall) |")
        lines.append(f"| Macro F1 | {100 * macro_f1:.2f}% | Unweighted mean of class F1 scores |")
        lines.append(f"| Matthews correlation (MCC) | {mcc:.4f} | Balanced correlation (-1 to +1) |")
        lines.append(f"| Cohen's kappa | {kappa:.4f} | Agreement above chance |")
    else:
        lines.append("Computed directly from the held-out confusion matrix above.")
        lines.append("")
        lines.append("| Overall metric | Value |")
        lines.append("| --- | ---: |")
        lines.append(f"| Test samples (N) | {total:,} ({correct:,} correct, {errors:,} errors) |")
        lines.append(f"| Accuracy | {100 * acc:.2f}% |")
        lines.append(f"| Balanced accuracy (macro recall) | {100 * bal_acc:.2f}% |")
        lines.append(f"| Macro precision | {100 * macro_p:.2f}% |")
        lines.append(f"| Macro F1 | {100 * macro_f1:.2f}% |")
        lines.append(f"| Weighted F1 | {100 * weighted_f1:.2f}% |")
        lines.append(f"| Matthews correlation (MCC) | {mcc:.4f} |")
        lines.append(f"| Cohen's kappa | {kappa:.4f} |")
        lines.append("")
        lines.append("<details>")
        lines.append(f"<summary>Per-class breakdown ({n_classes} classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>")
        lines.append("")
        lines.append("| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for i, lbl in enumerate(labels):
            lines.append(
                f"| {lbl} | {int(supports[i]):,} | {int(tps[i]):,} | {int(fps[i]):,} | {int(fns[i]):,} "
                f"| {100 * precs[i]:.2f}% | {100 * recs[i]:.2f}% | {100 * specs[i]:.2f}% | {100 * f1s[i]:.2f}% |"
            )
        lines.append("")
        lines.append("</details>")
    return "\n".join(lines)


def main():
    updated = 0
    failed = []
    for folder in sorted(ROOT.iterdir()):
        if not folder.is_dir():
            continue
        readme = folder / "README.md"
        txt = readme.read_text()
        m_sec = re.search(r"(## Confusion [Mm]atrix\n.*?)(?=\n## |\Z)", txt, re.S)
        if not m_sec:
            continue
        sec = m_sec.group(1)
        # Remove any previous enrichment block for idempotency
        sec_clean = re.sub(r"\n### Detailed classification metrics\n.*", "", sec, flags=re.S).rstrip()
        labels, cm = parse_matrix_from_section(sec_clean)
        if cm is None:
            failed.append(folder.name)
            continue
        block = format_metrics_block(labels, cm)
        new_sec = sec_clean + "\n\n" + block + "\n"
        new_txt = txt[: m_sec.start()] + new_sec + txt[m_sec.end() :]
        readme.write_text(new_txt)
        updated += 1
        print(f"OK  {folder.name:32s}  {cm.shape[0]:2d}x{cm.shape[1]:<2d}  N={int(cm.sum()):6d}  acc={100*np.trace(cm)/cm.sum():.2f}%  MCC={compute_multiclass_mcc(cm):.4f}")
    print(f"\nEnriched {updated} classification READMEs. Failed to parse: {failed}")


if __name__ == "__main__":
    main()
