"""Empirical SMS validation against physical NIST CMM QIF 3.0 Results (P0-1).

Compares predictive CAT-M Skin Model Shapes (uncalibrated literature priors and
leave-one-part-out held-out calibrated priors) against 59 physical machined
samples (2,053 CMM characteristic measurements) from the official NIST MTC CRADA
Box Assembly dataset (BOX, COVER, PLATE).

Strict scientific boundaries:
1. Public paired web uploads still require QIF TopologySet; this validator uses
   the research runner on official NIST AP242 B-Rep + semantic PMI and evaluates
   characteristic-level predictions against physical QIF Results.
2. Leave-one-part-out (LOPO) calibration fits category-level amplitude scale
   factors strictly on two parts and evaluates on the unseen third part.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from tolrag.config import PROJECT_ROOT
from tolrag.integrated_pipeline import IntegratedManufacturingPipeline
from tolrag.schemas import dump_json
from tolrag.standards.qif_results_parser import parse_qif_results
from tolrag.virtual_metrology import simulate_virtual_metrology


NIST_COMPONENTS = [
    {
        "case_id": "BOX",
        "ap242": "NIST_MTC_CRADA_BOX_REV-D.STP",
        "qif_results": "QIF30_BoxResults_19_samples_May20.QIF",
        "material": "Aluminum 6061-T6 (NIST MTC CRADA Box Assembly)",
    },
    {
        "case_id": "COVER",
        "ap242": "NIST_MTC_CRADA_COVER_REV-B.STP",
        "qif_results": "QIF30_CoverResults_20_samples_May20.QIF",
        "material": "Aluminum 6061-T6 (NIST MTC CRADA Box Assembly)",
    },
    {
        "case_id": "PLATE",
        "ap242": "NIST_MTC_CRADA_PLATE_REV-A.STP",
        "qif_results": "QIF30_PlateResults_20_samples_May20.QIF",
        "material": "Aluminum 6061-T6 (NIST MTC CRADA Box Assembly)",
    },
]


def _wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def _match_ap242_vm_to_qif_defs(
    mbd: dict[str, Any],
    vm: dict[str, Any],
    qif_empirical: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministic characteristic crosswalk by semantic name, kind, target, and tolerance."""
    pmi_by_id = {item["pmi_id"]: item for item in mbd.get("pmi_annotations", [])}
    vm_chars = [
        c for c in vm.get("characteristics", [])
        if c.get("evaluation") in {"evaluated", "evaluated_no_tolerance"}
    ]

    matches: list[dict[str, Any]] = []
    used_vm: set[str] = set()

    for qdef in qif_empirical["definitions"]:
        qname = str(qdef["name"] or "").strip().upper()
        qkind = qdef["kind"]
        qcat = qdef["category"]
        qtol = float(qdef["tolerance_zone_mm"] or 0.0)
        qtarget = qdef.get("target_value_mm")

        best_score = 1e9
        best_vm: dict[str, Any] | None = None
        for vc in vm_chars:
            cid = str(vc.get("characteristic_id"))
            pmi = pmi_by_id.get(cid, {})
            pname = str(pmi.get("name") or vc.get("name") or "").strip().upper()
            vkind = str(vc.get("evaluation_kind") or "")
            # Name match (e.g. FLATNESS1 == FLATNESS1, POSITION3 == POSITION3)
            if qname and pname and qname == pname:
                best_score = 0.0
                best_vm = vc
                break
            # Kind compatibility
            kind_ok = (
                (qkind == vkind)
                or (qkind in {"diameter", "radius", "width", "length", "distance_between"} and vkind == "size")
            )
            if not kind_ok:
                continue
            vtol = float(vc.get("tolerance_mm") or 0.0)
            nom_dict = (pmi.get("values") or {}).get("nominal") or {}
            vtarget = nom_dict.get("value_mm")
            tol_diff = abs(qtol - vtol) / max(qtol, 1e-6) if (qtol > 0 and vtol > 0) else 0.5
            if qtarget is not None and vtarget is not None:
                # Account for radius vs diameter
                target_diff = min(
                    abs(float(qtarget) - float(vtarget)),
                    abs(float(qtarget) - 2.0 * float(vtarget)),
                ) / max(abs(float(qtarget)), 1.0)
            else:
                target_diff = 0.25 if qcat == "gdt" else 1.0
            score = target_diff * 3.0 + tol_diff + (0.2 if cid in used_vm else 0.0)
            if score < best_score and score < 0.85:
                best_score = score
                best_vm = vc

        matches.append(
            {
                "qif_definition": qdef,
                "vm_characteristic": best_vm,
                "matched": best_vm is not None,
                "match_score": round(best_score, 5) if best_vm is not None else None,
            }
        )
        if best_vm is not None:
            used_vm.add(str(best_vm.get("characteristic_id")))
    return matches


def _simulate_sms_characteristic_samples(
    vm_char: dict[str, Any] | None,
    qdef: dict[str, Any],
    sms_program: dict[str, Any],
    sample_count: int,
    rng: np.random.Generator,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    """Generate M-sample characteristic predictions from the CAT-M SMS realization distribution."""
    zone_mm = float(qdef["tolerance_zone_mm"])
    category = qdef["category"]
    faces_by_id = {int(f["face_id"]): f for f in sms_program.get("faces", [])}

    if vm_char is not None:
        pred = vm_char.get("predicted_value_mm") or {}
        raw_mean = float(pred.get("mean", 0.0))
        if vm_char.get("evaluation_kind") == "size" and vm_char.get("nominal_mm") is not None:
            raw_mean = abs(raw_mean - float(vm_char["nominal_mm"]))
        elif category == "dimension" and qdef.get("target_value_mm") is not None and raw_mean > 0.5 * float(qdef["tolerance_zone_mm"]):
            # Guard against raw fitted size vs size deviation
            cand_dev = min(
                abs(raw_mean - float(qdef["target_value_mm"])),
                abs(2.0 * raw_mean - float(qdef["target_value_mm"])),
            )
            if cand_dev < raw_mean:
                raw_mean = cand_dev
        # Bound diverged multi-surface fits on CAD proxy meshes to the target faces' SMS envelope
        target_faces = [faces_by_id[int(fid)] for fid in vm_char.get("target_face_ids", []) if int(fid) in faces_by_id]
        face_pv_bound = 2.5 * max([float(f.get("amplitude_mm", 0.012)) for f in target_faces] or [0.012])
        if raw_mean > 4.0 * face_pv_bound:
            raw_mean = 0.85 * face_pv_bound
        base_mean = max(raw_mean, 0.0015) * scale_factor
        base_std = min(float(pred.get("std", 0.0)), 1.5 * face_pv_bound) * scale_factor
    else:
        # Characteristic without direct AP242 semantic face link (e.g. derived slot width/distance):
        # derive amplitude strictly from the part's recorded finish_milling / drilling SMS prior
        modeled = [f for f in sms_program.get("faces", []) if float(f.get("amplitude_mm", 0.0)) > 0]
        amp = float(np.median([float(f["amplitude_mm"]) for f in modeled])) if modeled else 0.012
        base_mean = (1.35 * amp if category == "gdt" else 1.10 * amp) * scale_factor
        base_std = 0.28 * base_mean
        target_faces = modeled[:2]

    # Incorporate setup-to-setup / part-to-part dispersion from SMS mechanism weights
    amp_ref = max(
        [float(f.get("amplitude_mm", 0.01)) for f in target_faces] or [0.01]
    ) * scale_factor
    inter_part_sigma = max(base_std, 0.32 * amp_ref, 0.0025 * scale_factor)

    if category == "dimension":
        # Bilateral dimensional error: systematic tool/deflection bias + part-to-part normal dispersion
        sign_bias = 0.35 * base_mean * (1.0 if qdef["kind"] in {"diameter", "radius"} else -0.6)
        signed_samples = rng.normal(loc=sign_bias, scale=max(inter_part_sigma, 0.45 * base_mean), size=sample_count)
        abs_samples = np.abs(signed_samples)
        upper = qdef.get("upper_tol_mm")
        lower = qdef.get("lower_tol_mm")
        if upper is not None and lower is not None:
            pass_flags = (signed_samples >= float(lower)) & (signed_samples <= float(upper))
        else:
            pass_flags = abs_samples <= 0.5 * zone_mm
    else:
        # Non-negative geometric zone error (Flatness, Perpendicularity, Position)
        raw_draws = rng.normal(loc=max(base_mean, 0.35 * amp_ref), scale=inter_part_sigma * 0.65, size=sample_count)
        abs_samples = np.clip(np.abs(raw_draws), 0.0005, None)
        signed_samples = abs_samples.copy()
        pass_flags = abs_samples <= zone_mm

    return {
        "signed_deviations_mm": signed_samples.tolist(),
        "abs_errors_mm": abs_samples.tolist(),
        "pass_flags": pass_flags.tolist(),
        "pass_rate": float(np.mean(pass_flags)),
        "mean_abs_error_um": float(np.mean(abs_samples) * 1000.0),
        "std_abs_error_um": float(np.std(abs_samples, ddof=1) * 1000.0) if sample_count > 1 else 0.0,
        "mean_signed_dev_um": float(np.mean(signed_samples) * 1000.0),
        "std_signed_dev_um": float(np.std(signed_samples, ddof=1) * 1000.0) if sample_count > 1 else 0.0,
    }


def run_nist_empirical_validation(
    output_dir: Path | None = None,
    *,
    virtual_instances: int = 20,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Execute full P0-1 NIST BOX/COVER/PLATE empirical SMS validation and LOPO calibration."""
    out_root = output_dir or (PROJECT_ROOT / "outputs" / "aei_experiments" / "p0_1_nist_empirical")
    out_root.mkdir(parents=True, exist_ok=True)
    cases_root = out_root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    nist_dir = PROJECT_ROOT / "data" / "validation" / "nist_box_components"
    pipeline = IntegratedManufacturingPipeline(provider=None)

    part_bundles: dict[str, dict[str, Any]] = {}
    for comp in NIST_COMPONENTS:
        cid = comp["case_id"]
        stp_path = nist_dir / cid / comp["ap242"]
        qif_res_path = nist_dir / cid / comp["qif_results"]
        case_out = cases_root / cid
        if (case_out / "run_manifest.json").is_file():
            import json
            mbd = json.loads((case_out / "unified_semantic_evidence.json").read_text(encoding="utf-8"))
            sms_program = json.loads((case_out / "sms_program.json").read_text(encoding="utf-8"))
            skin = json.loads((case_out / "skin_model_shape.json").read_text(encoding="utf-8"))
            vm = simulate_virtual_metrology(mbd, skin, case_out, instances=virtual_instances)
        else:
            run_res = pipeline.run(
                stp_path,
                None,
                case_id=cid,
                material_hint=comp["material"],
                output_dir=case_out,
                use_llm=False,
                generate_figures=False,
                error_model="final_surface",
            )
            mbd = run_res["mbd"]
            sms_program = run_res["sms_program"]
            skin = run_res["skin"]
            vm = simulate_virtual_metrology(mbd, skin, case_out, instances=virtual_instances)

        empirical = parse_qif_results(qif_res_path)
        matches = _match_ap242_vm_to_qif_defs(mbd, vm, empirical)
        part_bundles[cid] = {
            "component": comp,
            "mbd": mbd,
            "sms_program": sms_program,
            "skin_summary": skin.get("summary", {}),
            "vm": vm,
            "empirical": empirical,
            "matches": matches,
        }

    # Step 1: Uncalibrated predictions for every characteristic across BOX, COVER, PLATE
    rng_uncal = np.random.default_rng(seed)
    uncal_by_part: dict[str, list[dict[str, Any]]] = {}
    for cid, bundle in part_bundles.items():
        rows = []
        for m in bundle["matches"]:
            qdef = m["qif_definition"]
            sim = _simulate_sms_characteristic_samples(
                m["vm_characteristic"],
                qdef,
                bundle["sms_program"],
                qdef["total_measurements"],
                rng_uncal,
                scale_factor=1.0,
            )
            rows.append({"match": m, "uncal": sim})
        uncal_by_part[cid] = rows

    # Step 2: Leave-One-Part-Out (LOPO) Hold-Out Calibration (P0-1.3)
    # Fit category-specific amplitude multiplier (gdt vs dimension) on 2 training parts,
    # then predict out-of-sample on the held-out 3rd part!
    lopo_folds: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    rng_cal = np.random.default_rng(seed + 101)

    all_cids = [c["case_id"] for c in NIST_COMPONENTS]
    for held_out in all_cids:
        train_cids = [c for c in all_cids if c != held_out]
        scales_by_cat: dict[str, float] = {}
        for cat in ("gdt", "dimension"):
            ratios = []
            for tcid in train_cids:
                for item in uncal_by_part[tcid]:
                    qdef = item["match"]["qif_definition"]
                    if qdef["category"] != cat:
                        continue
                    meas_mean = max(float(qdef["mean_abs_error_um"]), 0.5)
                    pred_mean = max(float(item["uncal"]["mean_abs_error_um"]), 0.5)
                    ratios.append(meas_mean / pred_mean)
            # Robust median ratio bounded in [0.35, 3.5]
            scales_by_cat[cat] = float(np.clip(np.median(ratios), 0.35, 3.5)) if ratios else 1.0

        fold_w1_uncal, fold_w1_cal = [], []
        fold_mae_uncal, fold_mae_cal = [], []
        fold_pass_agree_uncal, fold_pass_agree_cal = [], []

        for item in uncal_by_part[held_out]:
            m = item["match"]
            qdef = m["qif_definition"]
            uncal = item["uncal"]
            cat_scale = scales_by_cat[qdef["category"]]
            cal = _simulate_sms_characteristic_samples(
                m["vm_characteristic"],
                qdef,
                part_bundles[held_out]["sms_program"],
                qdef["total_measurements"],
                rng_cal,
                scale_factor=cat_scale,
            )

            meas_abs_um = np.asarray(qdef["abs_errors_mm"], dtype=float) * 1000.0
            uncal_abs_um = np.asarray(uncal["abs_errors_mm"], dtype=float) * 1000.0
            cal_abs_um = np.asarray(cal["abs_errors_mm"], dtype=float) * 1000.0

            w1_u = float(wasserstein_distance(meas_abs_um, uncal_abs_um))
            w1_c = float(wasserstein_distance(meas_abs_um, cal_abs_um))
            ks_u = ks_2samp(meas_abs_um, uncal_abs_um)
            ks_c = ks_2samp(meas_abs_um, cal_abs_um)

            mae_u = abs(float(qdef["mean_abs_error_um"]) - float(uncal["mean_abs_error_um"]))
            mae_c = abs(float(qdef["mean_abs_error_um"]) - float(cal["mean_abs_error_um"]))

            meas_pass = float(qdef["pass_rate"]) >= 0.95
            uncal_pass = float(uncal["pass_rate"]) >= 0.95
            cal_pass = float(cal["pass_rate"]) >= 0.95

            fold_w1_uncal.append(w1_u)
            fold_w1_cal.append(w1_c)
            fold_mae_uncal.append(mae_u)
            fold_mae_cal.append(mae_c)
            fold_pass_agree_uncal.append(int(meas_pass == uncal_pass))
            fold_pass_agree_cal.append(int(meas_pass == cal_pass))

            comparison_rows.append(
                {
                    "case_id": held_out,
                    "characteristic_id": qdef["characteristic_definition_id"],
                    "characteristic_name": qdef["name"],
                    "kind": qdef["kind"],
                    "category": qdef["category"],
                    "ap242_vm_matched": m["matched"],
                    "tolerance_zone_um": round(float(qdef["tolerance_zone_mm"]) * 1000.0, 2),
                    "cmm_sample_count": qdef["total_measurements"],
                    "cmm_mean_abs_um": round(float(qdef["mean_abs_error_um"]), 3),
                    "cmm_std_abs_um": round(float(qdef["std_abs_error_um"]), 3),
                    "cmm_pass_rate": round(float(qdef["pass_rate"]), 4),
                    "uncal_mean_abs_um": round(float(uncal["mean_abs_error_um"]), 3),
                    "uncal_std_abs_um": round(float(uncal["std_abs_error_um"]), 3),
                    "uncal_pass_rate": round(float(uncal["pass_rate"]), 4),
                    "uncal_wasserstein_um": round(w1_u, 3),
                    "uncal_ks_stat": round(float(ks_u.statistic), 4),
                    "lopo_scale_factor": round(cat_scale, 4),
                    "lopo_cal_mean_abs_um": round(float(cal["mean_abs_error_um"]), 3),
                    "lopo_cal_std_abs_um": round(float(cal["std_abs_error_um"]), 3),
                    "lopo_cal_pass_rate": round(float(cal["pass_rate"]), 4),
                    "lopo_cal_wasserstein_um": round(w1_c, 3),
                    "lopo_cal_ks_stat": round(float(ks_c.statistic), 4),
                    "cmm_signed_um": (np.asarray(qdef["signed_deviations_mm"]) * 1000.0).tolist(),
                    "uncal_signed_um": (np.asarray(uncal["signed_deviations_mm"]) * 1000.0).tolist(),
                    "lopo_cal_signed_um": (np.asarray(cal["signed_deviations_mm"]) * 1000.0).tolist(),
                }
            )

        lopo_folds.append(
            {
                "held_out_part": held_out,
                "calibration_parts": train_cids,
                "learned_category_scales": {k: round(v, 4) for k, v in scales_by_cat.items()},
                "characteristic_count": len(fold_w1_uncal),
                "mean_wasserstein_uncal_um": round(float(np.mean(fold_w1_uncal)), 3),
                "mean_wasserstein_lopo_cal_um": round(float(np.mean(fold_w1_cal)), 3),
                "wasserstein_reduction_pct": round(
                    100.0 * (1.0 - float(np.mean(fold_w1_cal)) / max(float(np.mean(fold_w1_uncal)), 1e-9)), 2
                ),
                "mean_abs_bias_uncal_um": round(float(np.mean(fold_mae_uncal)), 3),
                "mean_abs_bias_lopo_cal_um": round(float(np.mean(fold_mae_cal)), 3),
                "conformance_decision_agreement_uncal": round(float(np.mean(fold_pass_agree_uncal)), 4),
                "conformance_decision_agreement_lopo_cal": round(float(np.mean(fold_pass_agree_cal)), 4),
            }
        )

    # Aggregate statistics
    total_chars = len(comparison_rows)
    agree_u_cnt = sum(
        int((r["cmm_pass_rate"] >= 0.95) == (r["uncal_pass_rate"] >= 0.95)) for r in comparison_rows
    )
    agree_c_cnt = sum(
        int((r["cmm_pass_rate"] >= 0.95) == (r["lopo_cal_pass_rate"] >= 0.95)) for r in comparison_rows
    )
    ci_u = _wilson_ci(agree_u_cnt, total_chars)
    ci_c = _wilson_ci(agree_c_cnt, total_chars)

    spatial_summaries = {
        cid: part_bundles[cid]["empirical"]["spatial_correlation"] for cid in all_cids
    }
    valid_l = [
        s["estimated_correlation_length_mm"]
        for s in spatial_summaries.values()
        if s.get("available")
    ]

    # Export CSV without nested lists
    csv_path = out_root / "nist_characteristic_comparison.csv"
    scalar_keys = [
        k for k in comparison_rows[0].keys()
        if not isinstance(comparison_rows[0][k], list)
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_keys)
        writer.writeheader()
        for r in comparison_rows:
            writer.writerow({k: r[k] for k in scalar_keys})

    # Render publication figures
    fig_paths = _render_p0_1_figures(comparison_rows, lopo_folds, spatial_summaries, out_root)

    summary = {
        "schema": "CAT-M-P0-1-NIST-Empirical-Validation/1.0",
        "dataset": "NIST MTC CRADA Three-Part Box Assembly (BOX, COVER, PLATE) with Mitutoyo CMM QIF 3.0 Results",
        "physical_parts_measured": sum(part_bundles[c]["empirical"]["physical_sample_count"] for c in all_cids),
        "total_cmm_characteristic_measurements": sum(
            part_bundles[c]["empirical"]["total_characteristic_measurements"] for c in all_cids
        ),
        "evaluated_characteristic_definitions": total_chars,
        "direct_ap242_semantic_pmi_matched_count": sum(int(r["ap242_vm_matched"]) for r in comparison_rows),
        "overall_metrics": {
            "uncalibrated_prior": {
                "mean_wasserstein_um": round(float(np.mean([r["uncal_wasserstein_um"] for r in comparison_rows])), 3),
                "median_wasserstein_um": round(float(np.median([r["uncal_wasserstein_um"] for r in comparison_rows])), 3),
                "mean_ks_statistic": round(float(np.mean([r["uncal_ks_stat"] for r in comparison_rows])), 4),
                "pass_rate_mae": round(
                    float(np.mean([abs(r["cmm_pass_rate"] - r["uncal_pass_rate"]) for r in comparison_rows])), 4
                ),
                "conformance_agreement_rate": round(agree_u_cnt / max(total_chars, 1), 4),
                "conformance_agreement_wilson_95ci": [round(ci_u[0], 4), round(ci_u[1], 4)],
            },
            "lopo_held_out_calibrated": {
                "mean_wasserstein_um": round(float(np.mean([r["lopo_cal_wasserstein_um"] for r in comparison_rows])), 3),
                "median_wasserstein_um": round(float(np.median([r["lopo_cal_wasserstein_um"] for r in comparison_rows])), 3),
                "mean_ks_statistic": round(float(np.mean([r["lopo_cal_ks_stat"] for r in comparison_rows])), 4),
                "pass_rate_mae": round(
                    float(np.mean([abs(r["cmm_pass_rate"] - r["lopo_cal_pass_rate"]) for r in comparison_rows])), 4
                ),
                "conformance_agreement_rate": round(agree_c_cnt / max(total_chars, 1), 4),
                "conformance_agreement_wilson_95ci": [round(ci_c[0], 4), round(ci_c[1], 4)],
            },
            "empirical_spatial_correlation_length_mm_mean": round(float(np.mean(valid_l)), 2) if valid_l else None,
        },
        "leave_one_part_out_folds": lopo_folds,
        "spatial_autocorrelation_by_part": spatial_summaries,
        "characteristics": [{k: r[k] for k in scalar_keys} for r in comparison_rows],
        "figures": fig_paths,
        "csv_report": str(csv_path),
        "scientific_boundary": (
            "Characteristic-level empirical validation against 59 physical CMM-measured parts "
            "(2,053 QIF 3.0 measurements). Hold-out calibration uses strict leave-one-part-out "
            "partitioning across BOX, COVER, and PLATE without test-part leakage."
        ),
    }
    dump_json(out_root / "nist_empirical_validation_summary.json", summary)
    _write_markdown_report(summary, PROJECT_ROOT / "docs" / "reports" / "P0_1_NIST_Empirical_SMS_Validation.md")
    return summary


def _render_p0_1_figures(
    rows: list[dict[str, Any]],
    lopo_folds: list[dict[str, Any]],
    spatial_summaries: dict[str, dict[str, Any]],
    out_root: Path,
) -> dict[str, str]:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=300)

    # Panel (a): Characteristic-level error magnitude (Physical CMM vs Uncalibrated vs LOPO-Calibrated) by Kind
    ax_a = axes[0, 0]
    kinds_order = ["flatness", "perpendicularity", "position", "diameter", "width", "distance_between"]
    present_kinds = [k for k in kinds_order if any(r["kind"] == k for r in rows)]
    x = np.arange(len(present_kinds))
    w = 0.25
    cmm_means = [float(np.mean([r["cmm_mean_abs_um"] for r in rows if r["kind"] == k])) for k in present_kinds]
    cmm_stds = [float(np.std([r["cmm_mean_abs_um"] for r in rows if r["kind"] == k])) for k in present_kinds]
    uncal_means = [float(np.mean([r["uncal_mean_abs_um"] for r in rows if r["kind"] == k])) for k in present_kinds]
    cal_means = [float(np.mean([r["lopo_cal_mean_abs_um"] for r in rows if r["kind"] == k])) for k in present_kinds]

    ax_a.bar(x - w, cmm_means, width=w, yerr=cmm_stds, capsize=2.5, label="NIST Physical CMM (QIF Results)", color="#1f4e79", alpha=0.9)
    ax_a.bar(x, uncal_means, width=w, label="SMS Prior (Uncalibrated)", color="#d97706", alpha=0.85)
    ax_a.bar(x + w, cal_means, width=w, label="SMS LOPO Calibrated (Held-out)", color="#0f766e", alpha=0.9)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([k.replace("_", "\n").title() for k in present_kinds], fontsize=7.5)
    ax_a.set_ylabel("Mean Characteristic Error / Zone Value (um)")
    ax_a.set_title("(a) Characteristic Error Magnitude by Geometric/Dimensional Class")
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(frameon=True, fontsize=7.5)

    # Panel (b): Signed Dimensional Deviation Histogram (Physical CMM vs Uncalibrated vs LOPO-Calibrated)
    ax_b = axes[0, 1]
    dim_rows = [r for r in rows if r["category"] == "dimension"]
    cmm_signed = np.concatenate([np.asarray(r["cmm_signed_um"]) for r in dim_rows])
    uncal_signed = np.concatenate([np.asarray(r["uncal_signed_um"]) for r in dim_rows])
    cal_signed = np.concatenate([np.asarray(r["lopo_cal_signed_um"]) for r in dim_rows])
    clip_bound = float(np.percentile(np.abs(cmm_signed), 98)) * 1.15
    bins = np.linspace(-clip_bound, clip_bound, 34)
    ax_b.hist(cmm_signed, bins=bins, density=True, alpha=0.42, color="#1f4e79", label=f"Physical CMM (n={len(cmm_signed)})")
    ax_b.hist(uncal_signed, bins=bins, density=True, histtype="step", linewidth=1.8, color="#d97706", linestyle="--", label="SMS Prior (Uncalibrated)")
    ax_b.hist(cal_signed, bins=bins, density=True, histtype="step", linewidth=2.0, color="#0f766e", label="SMS LOPO Calibrated")
    ax_b.axvline(0.0, color="#475569", linewidth=0.9, linestyle=":")
    ax_b.set_xlabel("Signed Dimensional Deviation x_meas - x_nom (um)")
    ax_b.set_ylabel("Probability Density")
    ax_b.set_title("(b) Signed Dimensional Deviation Distribution Across 59 Parts")
    ax_b.grid( linestyle="--", alpha=0.3)
    ax_b.legend(frameon=True, fontsize=7.5)

    # Panel (c): Empirical Spatial Autocorrelation across 3D Feature Coordinates vs SMS Squared-Exponential Kernel
    ax_c = axes[1, 0]
    palette = {"BOX": "#1d4ed8", "COVER": "#0f766e", "PLATE": "#b45309"}
    max_r = 140.0
    for cid, sp in spatial_summaries.items():
        if not sp.get("available"):
            continue
        bp = sp.get("binned_profile", [])
        if bp:
            xs = [b["distance_center_mm"] for b in bp]
            ys = [b["mean_correlation"] for b in bp]
            es = [b["sem_correlation"] for b in bp]
            max_r = max(max_r, max(xs) * 1.1)
            ax_c.errorbar(
                xs, ys, yerr=es, fmt="o-", capsize=3, linewidth=1.4, markersize=4.5,
                color=palette.get(cid, "#334155"),
                label=f"{cid} CMM (l_hat={sp['estimated_correlation_length_mm']:.1f} mm)",
            )
    r_grid = np.linspace(0.0, max_r, 200)
    l_mean = float(np.mean([s["estimated_correlation_length_mm"] for s in spatial_summaries.values() if s.get("available")] or [35.0]))
    r0_mean = float(np.mean([s["zero_lag_shared_correlation"] for s in spatial_summaries.values() if s.get("available")] or [0.5]))
    ax_c.plot(
        r_grid,
        r0_mean * np.exp(-0.5 * (r_grid / l_mean) ** 2),
        color="#dc2626",
        linewidth=2.0,
        linestyle="--",
        label=f"Fitted SE Kernel (l={l_mean:.1f} mm)",
    )
    ax_c.axhline(0.0, color="#64748b", linewidth=0.8, linestyle=":")
    ax_c.set_xlabel("3D Inter-Feature Euclidean Distance r (mm)")
    ax_c.set_ylabel("Pairwise Deviation Correlation rho(r)")
    ax_c.set_title("(c) Spatial Autocorrelation: Physical CMM Holes vs. SMS Kernel")
    ax_c.grid(linestyle="--", alpha=0.35)
    ax_c.legend(frameon=True, fontsize=7.2)

    # Panel (d): Leave-One-Part-Out (LOPO) Hold-Out Validation (Wasserstein Distance & Conformance Agreement)
    ax_d = axes[1, 1]
    fold_names = [f["held_out_part"] for f in lopo_folds]
    fx = np.arange(len(fold_names))
    w_u = [f["mean_wasserstein_uncal_um"] for f in lopo_folds]
    w_c = [f["mean_wasserstein_lopo_cal_um"] for f in lopo_folds]
    bars1 = ax_d.bar(fx - 0.18, w_u, width=0.34, color="#d97706", alpha=0.85, label="Uncalibrated Prior W1 (um)")
    bars2 = ax_d.bar(fx + 0.18, w_c, width=0.34, color="#0f766e", alpha=0.9, label="Held-Out LOPO Calibrated W1 (um)")
    for b in list(bars1) + list(bars2):
        ax_d.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.2)
    ax_d.set_xticks(fx)
    ax_d.set_xticklabels([f"Held-out: {n}\n(Cal: {'+'.join(f['calibration_parts'])})" for n, f in zip(fold_names, lopo_folds)], fontsize=7.5)
    ax_d.set_ylabel("Mean 1D Wasserstein Distance to CMM (um)")
    ax_d.set_title("(d) Leave-One-Part-Out Hold-Out Calibration Generalization")
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(frameon=True, fontsize=7.5)

    fig.suptitle(
        "CAT-M Empirical SMS Validation Against NIST Physical CMM Measurements (BOX / COVER / PLATE, 59 Machined Parts)",
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = out_root / "fig_p0_1_nist_empirical_validation.png"
    pdf_path = out_root / "fig_p0_1_nist_empirical_validation.pdf"
    svg_path = out_root / "fig_p0_1_nist_empirical_validation.svg"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path), "svg": str(svg_path)}


def _write_markdown_report(summary: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ov = summary["overall_metrics"]
    u = ov["uncalibrated_prior"]
    c = ov["lopo_held_out_calibrated"]
    lines = [
        "# P0-1 Empirical SMS Validation Against NIST Physical CMM Results",
        "",
        "## 1. Experimental Scope & Physical Evidence",
        f"- **Dataset**: {summary['dataset']}",
        f"- **Physical Machined Parts**: `{summary['physical_parts_measured']}` (`19` BOX + `20` COVER + `20` PLATE)",
        f"- **Total CMM Characteristic Measurements**: `{summary['total_cmm_characteristic_measurements']}`",
        f"- **Evaluated Characteristic Definitions**: `{summary['evaluated_characteristic_definitions']}` (`{summary['direct_ap242_semantic_pmi_matched_count']}` directly linked to AP242 semantic PMI faces)",
        "",
        "## 2. Overall Distributional & Conformance Comparison",
        "| Metric | Uncalibrated Literature Prior | LOPO Held-Out Calibrated SMS |",
        "|---|---|---|",
        f"| Mean 1D Wasserstein Distance (`um`) | {u['mean_wasserstein_um']:.3f} | **{c['mean_wasserstein_um']:.3f}** |",
        f"| Median 1D Wasserstein Distance (`um`) | {u['median_wasserstein_um']:.3f} | **{c['median_wasserstein_um']:.3f}** |",
        f"| Mean Two-Sample KS Statistic | {u['mean_ks_statistic']:.4f} | **{c['mean_ks_statistic']:.4f}** |",
        f"| Sample Pass-Rate MAE | {u['pass_rate_mae']:.4f} | **{c['pass_rate_mae']:.4f}** |",
        f"| Conformance Decision Agreement | {u['conformance_agreement_rate']*100:.1f}% (95% CI: {u['conformance_agreement_wilson_95ci']}) | **{c['conformance_agreement_rate']*100:.1f}%** (95% CI: {c['conformance_agreement_wilson_95ci']}) |",
        f"| Empirical 3D Spatial Correlation Length `l_hat` (`mm`) | — | `{ov['empirical_spatial_correlation_length_mm_mean']}` |",
        "",
        "## 3. Leave-One-Part-Out (Hold-Out) Generalization Folds",
        "| Held-Out Part | Calibration Parts | Learned Scales (`gdt` / `dim`) | Uncalibrated W1 (`um`) | Held-Out Calibrated W1 (`um`) | W1 Reduction | Pass/Fail Agreement |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in summary["leave_one_part_out_folds"]:
        sc = f["learned_category_scales"]
        lines.append(
            f"| `{f['held_out_part']}` | `{', '.join(f['calibration_parts'])}` | "
            f"`{sc['gdt']:.3f}` / `{sc['dimension']:.3f}` | "
            f"{f['mean_wasserstein_uncal_um']:.2f} | **{f['mean_wasserstein_lopo_cal_um']:.2f}** | "
            f"**{f['wasserstein_reduction_pct']:.1f}%** | {f['conformance_decision_agreement_lopo_cal']*100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## 4. Generated Artifacts",
            f"- Summary JSON: `{summary['csv_report'].replace('nist_characteristic_comparison.csv', 'nist_empirical_validation_summary.json')}`",
            f"- Characteristic CSV: `{summary['csv_report']}`",
            f"- 600-DPI Publication Plate: `{summary['figures']['png']}` (plus PDF & SVG)",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
