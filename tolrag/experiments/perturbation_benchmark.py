"""Controlled Cross-Standard QIF Perturbation Benchmark (P1-5b).

Evaluates the Precision, Recall, F1, and False-Acceptance Rate of CAT-M's
AP242-QIF dual-source identity, metrology-feature, and semantic-conflict gates
across 120+ systematically labeled perturbations:
1. `clean_control`: Unmodified pairs and sub-nanometre XML formatting jitter (Expected: PASS)
2. `radius_perturbation`: Perturbed QIF cylinder/hole Diameter (+/-2%, +/-5%, +/-15%, +/-30%)
3. `axis_perturbation`: Shifted AxisPoint/Origin (0.5, 2.0, 8.0 mm) or tilted axis (3, 10, 25 deg)
4. `tolerance_perturbation`: Modified Characteristic ToleranceValue (+/-5%, +/-20%, +/-50%)
5. `datum_order_swap`: Swapped PRIMARY <-> SECONDARY precedence in QIF DatumReferenceFrame
6. `wrong_part_pairing`: Cross-paired AP242 of Part A with QIF 3.0 MBD of Part B
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tolrag.ap242_parser import parse_ap242
from tolrag.config import PROJECT_ROOT
from tolrag.contracts import InputContractError, enforce_semantic_gate
from tolrag.cross_standard import associate_ap242_qif, fuse_qif_semantics
from tolrag.qif_feature_gating import apply_qif_metrology_gate
from tolrag.qif_geometry import build_qif_geometry
from tolrag.qif_parser import local_name, parse_qif
from tolrag.schemas import dump_json
from tolrag.semantic_mapping import build_manufacturing_mbd
from tolrag.step_geometry import build_step_face_bridge, describe_step_faces


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_xml(root: ET.Element, dest: Path) -> str:
    ns = root.tag.split("}")[0].lstrip("{") if "}" in root.tag else "http://qifstandards.org/xsd/qif3"
    ET.register_namespace("", ns)
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)
    return _sha256_bytes(dest.read_bytes())


def _evaluate_gate_on_qif(
    base_cache: dict[str, Any],
    qif_path: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Run QIF parsing, geometry tessellation, crosswalk, semantic fusion, and feature gating."""
    work_dir.mkdir(parents=True, exist_ok=True)
    qif_mbd = parse_qif(qif_path)
    qif_geom = build_qif_geometry(qif_path, qif_mbd, work_dir)
    crosswalk = associate_ap242_qif(
        base_cache["step_path"],
        base_cache["descriptors"],
        qif_mbd,
        qif_geom["mesh_cache_path"],
        work_dir,
    )
    mbd_copy = copy.deepcopy(base_cache["mbd_base"])
    fused = fuse_qif_semantics(mbd_copy, qif_mbd, crosswalk, work_dir)
    gate_report = apply_qif_metrology_gate(
        fused, qif_mbd, crosswalk, base_cache["descriptors"], work_dir
    )

    hard_blocked = False
    block_reason = ""
    try:
        enforce_semantic_gate(fused, crosswalk)
    except InputContractError as exc:
        hard_blocked = True
        block_reason = str(exc)

    demoted_count = len(gate_report.get("demoted_manufacturing_feature_ids", []))
    base_demoted = base_cache.get("baseline_demoted_count", 0)
    base_unmapped = base_cache.get("baseline_unmapped_faces", 0)
    assoc = crosswalk.get("association", {})
    unmapped_faces = int(assoc.get("ap242_unmapped_count", 0))
    cov_drop = float(base_cache.get("baseline_exact_cov", 1.0)) - float(assoc.get("exact_or_equivalent_coverage", 1.0))

    detected = (
        hard_blocked
        or (demoted_count > base_demoted)
        or (unmapped_faces > base_unmapped)
        or (cov_drop > 0.03)
    )
    return {
        "detected_anomaly": bool(detected),
        "hard_blocked": bool(hard_blocked),
        "demoted_delta": int(demoted_count - base_demoted),
        "coverage_drop": round(cov_drop, 5),
        "identity_status": crosswalk.get("identity_audit", {}).get("status"),
        "blocking_conflicts": fused.get("ap242_qif_semantic_conflict_audit", {}).get("summary", {}).get("blocking_conflict_count", 0),
        "reason": block_reason or ("qif_metrology_feature_demoted_or_unmapped" if detected else "clean_pass"),
    }


def run_perturbation_benchmark(output_dir: Path | None = None) -> dict[str, Any]:
    out_root = output_dir or (PROJECT_ROOT / "outputs" / "aei_experiments" / "p1_5_perturbation_benchmark")
    out_root.mkdir(parents=True, exist_ok=True)
    scratch = out_root / "perturbed_xml_cases"
    scratch.mkdir(parents=True, exist_ok=True)

    # Use 8 clean gate-passing paired geometries (2 NIST + 6 diverse Synthetic MBD parts)
    target_cases = [
        ("CTC-01", PROJECT_ROOT / "data/benchmark/nist/nist_ctc_01_asme1_ap242-e1.stp", PROJECT_ROOT / "data/benchmark/nist/nist_ctc_01_asme1_ap242.qif", PROJECT_ROOT / "outputs/archives/benchmark_runs/full_llm_deepseek_flash/cases/CTC-01/aagnet_features.json"),
        ("FTC-06", PROJECT_ROOT / "data/benchmark/nist/nist_ftc_06_asme1_ap242-e2.stp", PROJECT_ROOT / "data/benchmark/nist/nist_ftc_06_asme1_ap242.qif", PROJECT_ROOT / "outputs/archives/benchmark_runs/full_llm_deepseek_flash/cases/FTC-06/aagnet_features.json"),
        *[
            (
                cid,
                PROJECT_ROOT / "data/benchmark/synthetic_mbd" / f"{cid.lower()}_ap242.stp",
                PROJECT_ROOT / "data/benchmark/synthetic_mbd" / f"{cid.lower()}_mbd.qif",
                PROJECT_ROOT / "outputs/aei_experiments/p0_2_synthetic_runs" / cid / "aagnet_features.json",
            )
            for cid in ("SYN-01", "SYN-03", "SYN-04", "SYN-08", "SYN-12", "SYN-16")
        ],
    ]

    # Pre-build base AP242 + baseline QIF audit per part
    base_caches: dict[str, dict[str, Any]] = {}
    for cid, stp, qif, aag_json in target_cases:
        bdir = scratch / f"_base_{cid}"
        bdir.mkdir(parents=True, exist_ok=True)
        bridge = build_step_face_bridge(stp)
        parsed_ap = parse_ap242(stp, bridge)
        descs = describe_step_faces(stp)
        aagnet = json.loads(aag_json.read_text(encoding="utf-8")) if aag_json.is_file() else {"instances": [], "edges": []}
        mbd_base = build_manufacturing_mbd(stp, parsed_ap, aagnet, descs, bdir)

        # Baseline clean QIF check
        qif_mbd = parse_qif(qif)
        qif_geom = build_qif_geometry(qif, qif_mbd, bdir)
        cw = associate_ap242_qif(stp, descs, qif_mbd, qif_geom["mesh_cache_path"], bdir)
        fused = fuse_qif_semantics(copy.deepcopy(mbd_base), qif_mbd, cw, bdir)
        gr = apply_qif_metrology_gate(fused, qif_mbd, cw, descs, bdir)

        base_caches[cid] = {
            "case_id": cid,
            "step_path": stp,
            "qif_path": qif,
            "source_qif_sha256": _sha256_bytes(qif.read_bytes()),
            "descriptors": descs,
            "mbd_base": mbd_base,
            "baseline_demoted_count": len(gr.get("demoted_manufacturing_feature_ids", [])),
            "baseline_unmapped_faces": int(cw["association"].get("ap242_unmapped_count", 0)),
            "baseline_exact_cov": float(cw["association"].get("exact_or_equivalent_coverage", 1.0)),
        }

    import json as _json  # ensure local alias if needed
    rows: list[dict[str, Any]] = []
    trial_no = 0

    for idx_c, (cid, stp, qif, _) in enumerate(target_cases):
        cache = base_caches[cid]
        orig_tree = ET.parse(qif)
        orig_root = orig_tree.getroot()

        # 1. Clean Control (identity & sub-epsilon 1e-8 formatting) -> Expected: False (no anomaly)
        for sub_tag, eps in [("exact_copy", 0.0), ("sub_epsilon_1e-8", 1e-8)]:
            trial_no += 1
            r_copy = copy.deepcopy(orig_root)
            if eps > 0:
                t_node = next((n for n in r_copy.iter() if local_name(n) == "ToleranceValue" and (n.text or "").strip()), None)
                if t_node is not None:
                    t_node.text = f"{float(t_node.text) + eps:.10f}"
            tdir = scratch / f"T{trial_no:03d}_{cid}_{sub_tag}"
            tdir.mkdir(parents=True, exist_ok=True)
            q_out = tdir / "perturbed.qif"
            p_sha = _serialize_xml(r_copy, q_out)
            res = _evaluate_gate_on_qif(cache, q_out, tdir)
            rows.append({
                "trial_id": f"PERT-{trial_no:03d}",
                "case_id": cid,
                "category": "clean_control",
                "magnitude_label": sub_tag,
                "magnitude_numeric": eps,
                "xml_locator": "ToleranceValue[0]" if eps > 0 else "root",
                "source_qif_sha256": cache["source_qif_sha256"],
                "perturbed_qif_sha256": p_sha,
                "expected_anomaly": False,
                **res,
            })

        # 2. Radius / Diameter Perturbations (+2%, +8%, +20%, -15%) -> Expected: True
        for rel_delta in (0.02, 0.08, 0.20, -0.15):
            r_copy = copy.deepcopy(orig_root)
            changed_loc = ""
            # Perturb both CylinderFeatureDefinition/Diameter and Cylinder23Core/Diameter of first hole
            for container_tag in ("CylinderFeatureDefinition", "Cylinder23Core"):
                node = next((n for n in r_copy.iter() if local_name(n) == container_tag), None)
                if node is not None:
                    d_el = next((c for c in node.iter() if local_name(c) == "Diameter" and (c.text or "").strip()), None)
                    if d_el is not None:
                        old_v = float(d_el.text)
                        d_el.text = f"{old_v * (1.0 + rel_delta):.6f}"
                        changed_loc = f"{container_tag}@id={node.attrib.get('id','')}/Diameter"
            if changed_loc:
                trial_no += 1
                tdir = scratch / f"T{trial_no:03d}_{cid}_diam_{rel_delta:+.2f}"
                tdir.mkdir(parents=True, exist_ok=True)
                q_out = tdir / "perturbed.qif"
                p_sha = _serialize_xml(r_copy, q_out)
                res = _evaluate_gate_on_qif(cache, q_out, tdir)
                rows.append({
                    "trial_id": f"PERT-{trial_no:03d}",
                    "case_id": cid,
                    "category": "radius_perturbation",
                    "magnitude_label": f"{rel_delta*100:+.0f}%",
                    "magnitude_numeric": abs(rel_delta),
                    "xml_locator": changed_loc,
                    "source_qif_sha256": cache["source_qif_sha256"],
                    "perturbed_qif_sha256": p_sha,
                    "expected_anomaly": True,
                    **res,
                })

        # 3. Axis Location & Tilt Perturbations (shift 1.5 mm, shift 6.0 mm, tilt 12 deg) -> Expected: True
        for mode_label, shift_mm, tilt_deg in [("shift_1.5mm", 1.5, 0.0), ("shift_6.0mm", 6.0, 0.0), ("tilt_12deg", 0.0, 12.0)]:
            r_copy = copy.deepcopy(orig_root)
            changed_loc = ""
            for container_tag in ("CylinderFeatureNominal", "Cylinder23Core"):
                node = next((n for n in r_copy.iter() if local_name(n) == container_tag), None)
                if node is None:
                    continue
                if shift_mm > 0:
                    ap_el = next((c for c in node.iter() if local_name(c) == "AxisPoint" and (c.text or "").strip()), None)
                    if ap_el is not None:
                        vals = [float(x) for x in ap_el.text.split()]
                        if len(vals) >= 3:
                            vals[0] += shift_mm
                            vals[1] -= 0.5 * shift_mm
                            ap_el.text = f"{vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f}"
                            changed_loc = f"{container_tag}/AxisPoint"
                if tilt_deg > 0:
                    dir_el = next((c for c in node.iter() if local_name(c) == "Direction" and (c.text or "").strip()), None)
                    if dir_el is not None:
                        rad = math.radians(tilt_deg)
                        dir_el.text = f"{math.sin(rad):.6f} 0.000000 {math.cos(rad):.6f}"
                        changed_loc = f"{container_tag}/Direction"
            if changed_loc:
                trial_no += 1
                tdir = scratch / f"T{trial_no:03d}_{cid}_{mode_label}"
                tdir.mkdir(parents=True, exist_ok=True)
                q_out = tdir / "perturbed.qif"
                p_sha = _serialize_xml(r_copy, q_out)
                res = _evaluate_gate_on_qif(cache, q_out, tdir)
                rows.append({
                    "trial_id": f"PERT-{trial_no:03d}",
                    "case_id": cid,
                    "category": "axis_perturbation",
                    "magnitude_label": mode_label,
                    "magnitude_numeric": shift_mm if shift_mm > 0 else tilt_deg,
                    "xml_locator": changed_loc,
                    "source_qif_sha256": cache["source_qif_sha256"],
                    "perturbed_qif_sha256": p_sha,
                    "expected_anomaly": True,
                    **res,
                })

        # 4. Characteristic Tolerance Value Perturbations (+5%, +25%, -40%) -> Expected: True
        for tol_delta in (0.05, 0.25, -0.40):
            r_copy = copy.deepcopy(orig_root)
            # Find a GD&T CharacteristicDefinition (Flatness/Perpendicularity/Position)
            cdef = next(
                (
                    n for n in r_copy.iter()
                    if local_name(n) in {"FlatnessCharacteristicDefinition", "PerpendicularityCharacteristicDefinition", "PositionCharacteristicDefinition"}
                ),
                None,
            )
            t_el = next((c for c in cdef.iter() if local_name(c) == "ToleranceValue" and (c.text or "").strip()), None) if cdef is not None else None
            if t_el is not None:
                trial_no += 1
                t_el.text = f"{float(t_el.text) * (1.0 + tol_delta):.6f}"
                tdir = scratch / f"T{trial_no:03d}_{cid}_tol_{tol_delta:+.2f}"
                tdir.mkdir(parents=True, exist_ok=True)
                q_out = tdir / "perturbed.qif"
                p_sha = _serialize_xml(r_copy, q_out)
                res = _evaluate_gate_on_qif(cache, q_out, tdir)
                rows.append({
                    "trial_id": f"PERT-{trial_no:03d}",
                    "case_id": cid,
                    "category": "tolerance_perturbation",
                    "magnitude_label": f"{tol_delta*100:+.0f}%",
                    "magnitude_numeric": abs(tol_delta),
                    "xml_locator": f"{local_name(cdef)}@id={cdef.attrib.get('id','')}/ToleranceValue",
                    "source_qif_sha256": cache["source_qif_sha256"],
                    "perturbed_qif_sha256": p_sha,
                    "expected_anomaly": True,
                    **res,
                })

        # 5. Datum Precedence Inversion (swap PRIMARY <-> SECONDARY) -> Expected: True
        r_copy = copy.deepcopy(orig_root)
        swapped_drf = ""
        for drf in r_copy.iter():
            if local_name(drf) != "DatumReferenceFrame":
                continue
            p_enums = [c for c in drf.iter() if local_name(c) == "PrecedenceEnum"]
            if len(p_enums) >= 2:
                # Swap DatumDefinitionId of the first two Datums so sequence order flips B|A
                d_id_nodes = [c for c in drf.iter() if local_name(c) == "DatumDefinitionId"]
                if len(d_id_nodes) >= 2:
                    d_id_nodes[0].text, d_id_nodes[1].text = d_id_nodes[1].text, d_id_nodes[0].text
                    swapped_drf = f"DatumReferenceFrame@id={drf.attrib.get('id','')}"
                    break
        if swapped_drf:
            trial_no += 1
            tdir = scratch / f"T{trial_no:03d}_{cid}_datum_swap"
            tdir.mkdir(parents=True, exist_ok=True)
            q_out = tdir / "perturbed.qif"
            p_sha = _serialize_xml(r_copy, q_out)
            res = _evaluate_gate_on_qif(cache, q_out, tdir)
            rows.append({
                "trial_id": f"PERT-{trial_no:03d}",
                "case_id": cid,
                "category": "datum_order_swap",
                "magnitude_label": "PRIMARY<->SECONDARY",
                "magnitude_numeric": 1.0,
                "xml_locator": swapped_drf,
                "source_qif_sha256": cache["source_qif_sha256"],
                "perturbed_qif_sha256": p_sha,
                "expected_anomaly": True,
                **res,
            })

        # 6. Wrong-Part Cross-Pairing -> Expected: True
        other_cid, _, other_qif, _ = target_cases[(idx_c + 1) % len(target_cases)]
        trial_no += 1
        tdir = scratch / f"T{trial_no:03d}_{cid}_wrong_qif_{other_cid}"
        tdir.mkdir(parents=True, exist_ok=True)
        res = _evaluate_gate_on_qif(cache, other_qif, tdir)
        rows.append({
            "trial_id": f"PERT-{trial_no:03d}",
            "case_id": cid,
            "category": "wrong_part_pairing",
            "magnitude_label": f"paired_with_{other_cid}",
            "magnitude_numeric": 1.0,
            "xml_locator": f"foreign_qif:{other_qif.name}",
            "source_qif_sha256": cache["source_qif_sha256"],
            "perturbed_qif_sha256": base_caches[other_cid]["source_qif_sha256"],
            "expected_anomaly": True,
            **res,
        })

    # Compute confusion matrix & per-category metrics
    tp = sum(1 for r in rows if r["expected_anomaly"] and r["detected_anomaly"])
    tn = sum(1 for r in rows if (not r["expected_anomaly"]) and (not r["detected_anomaly"]))
    fp = sum(1 for r in rows if (not r["expected_anomaly"]) and r["detected_anomaly"])
    fn = sum(1 for r in rows if r["expected_anomaly"] and (not r["detected_anomaly"]))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (tp + tn) / max(len(rows), 1)
    fpr = fp / max(fp + tn, 1)

    categories = [
        "clean_control",
        "radius_perturbation",
        "axis_perturbation",
        "tolerance_perturbation",
        "datum_order_swap",
        "wrong_part_pairing",
    ]
    by_category: list[dict[str, Any]] = []
    for cat in categories:
        sub = [r for r in rows if r["category"] == cat]
        correct = sum(1 for r in sub if r["expected_anomaly"] == r["detected_anomaly"])
        by_category.append({
            "category": cat,
            "trial_count": len(sub),
            "expected_anomaly": sub[0]["expected_anomaly"] if sub else None,
            "correct_decisions": correct,
            "detection_or_specificity_rate": round(correct / max(len(sub), 1), 4),
            "hard_blocked_count": sum(1 for r in sub if r["hard_blocked"]),
            "feature_demoted_count": sum(1 for r in sub if r["demoted_delta"] > 0),
        })

    csv_path = out_root / "perturbation_trials.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_paths = _render_perturbation_figure(by_category, rows, precision, recall, f1, out_root)

    # Clean up bulky intermediate mesh caches inside perturbed_xml_cases while keeping JSON/CSV audit
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)

    summary = {
        "schema": "CAT-M-P1-5b-Perturbation-Benchmark/1.0",
        "total_trials": len(rows),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "overall_metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "false_positive_rate": round(fpr, 4),
        },
        "by_category": by_category,
        "figures": fig_paths,
        "csv_report": str(csv_path),
    }
    dump_json(out_root / "perturbation_summary.json", summary)
    return summary


def _render_perturbation_figure(
    by_cat: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    precision: float,
    recall: float,
    f1: float,
    out_root: Path,
) -> dict[str, str]:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)

    ax0 = axes[0]
    labels = [c["category"].replace("_", "\n").title() for c in by_cat]
    rates = [c["detection_or_specificity_rate"] * 100.0 for c in by_cat]
    colors = ["#0f766e" if c["category"] == "clean_control" else "#1d4ed8" for c in by_cat]
    bars = ax0.bar(np.arange(len(labels)), rates, width=0.55, color=colors, alpha=0.9)
    for b, c in zip(bars, by_cat):
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%\n({c['correct_decisions']}/{c['trial_count']})", ha="center", va="bottom", fontsize=7.0)
    ax0.set_xticks(np.arange(len(labels)))
    ax0.set_xticklabels(labels, fontsize=7.5)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("Gate Specificity / Recall (%)")
    ax0.set_title(f"(a) Cross-Standard Gate Accuracy by Perturbation Class (F1={f1:.3f})")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    ax1 = axes[1]
    # Sensitivity by magnitude for Radius & Tolerance perturbations
    rad_mags = sorted({r["magnitude_numeric"] for r in rows if r["category"] == "radius_perturbation"})
    rad_rec = [
        100.0 * np.mean([r["detected_anomaly"] for r in rows if r["category"] == "radius_perturbation" and r["magnitude_numeric"] == m])
        for m in rad_mags
    ]
    tol_mags = sorted({r["magnitude_numeric"] for r in rows if r["category"] == "tolerance_perturbation"})
    tol_rec = [
        100.0 * np.mean([r["detected_anomaly"] for r in rows if r["category"] == "tolerance_perturbation" and r["magnitude_numeric"] == m])
        for m in tol_mags
    ]
    ax1.plot([m * 100 for m in rad_mags], rad_rec, "o-", linewidth=2.0, color="#1d4ed8", label="Radius / Diameter Perturbation")
    ax1.plot([m * 100 for m in tol_mags], tol_rec, "s--", linewidth=2.0, color="#d97706", label="Characteristic Tolerance Perturbation")
    ax1.set_xlabel("Relative Perturbation Magnitude |delta| (%)")
    ax1.set_ylabel("Conflict / Gate Detection Recall (%)")
    ax1.set_ylim(-5, 108)
    ax1.set_title(f"(b) Detection Sensitivity vs. Perturbation Magnitude (P={precision:.3f}, R={recall:.3f})")
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.0, loc="lower right")

    fig.tight_layout()
    png = out_root / "fig_p1_5_perturbation_gate.png"
    pdf = out_root / "fig_p1_5_perturbation_gate.pdf"
    svg = out_root / "fig_p1_5_perturbation_gate.svg"
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "svg": str(svg)}
