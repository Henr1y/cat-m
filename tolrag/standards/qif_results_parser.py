"""Parser for QIF 3.x Measurement Results (CMM physical inspection datasets).

Extracts multi-sample physical feature and characteristic measurements (such as
the NIST MTC CRADA BOX/COVER/PLATE QIF 3.0 datasets) while keeping measurement
evidence strictly distinct from MBD product topology.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from defusedxml import ElementTree as SafeET

from tolrag.qif_parser import _primary_units, _to_mm, local_name


def _text(node: Any, child_name: str, default: str = "") -> str:
    for item in node:
        if local_name(item) == child_name:
            return (item.text or "").strip()
    return default


def _deep_text(node: Any, child_name: str, default: str = "") -> str:
    for item in node.iter():
        if local_name(item) == child_name:
            return (item.text or "").strip()
    return default


def _float_or_none(value: str) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _vec3(text: str) -> list[float] | None:
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", text or "")]
    return nums[:3] if len(nums) >= 3 else None


def _normalize_kind(qif_def_tag: str) -> tuple[str, str]:
    stem = (
        qif_def_tag.removesuffix("CharacteristicDefinition")
        .removesuffix("CharacteristicNominal")
        .removesuffix("CharacteristicItem")
        .removesuffix("CharacteristicMeasurement")
    )
    low = stem.lower()
    if "flatness" in low:
        return "flatness", "gdt"
    if "perpendicularity" in low:
        return "perpendicularity", "gdt"
    if "parallelism" in low:
        return "parallelism", "gdt"
    if "position" in low:
        return "position", "gdt"
    if "profile" in low:
        return "profile", "gdt"
    if "cylindricity" in low:
        return "cylindricity", "gdt"
    if "circularity" in low:
        return "circularity", "gdt"
    if "diameter" in low:
        return "diameter", "dimension"
    if "radius" in low:
        return "radius", "dimension"
    if "width" in low:
        return "width", "dimension"
    if "length" in low:
        return "length", "dimension"
    if "distancebetween" in low or "distance" in low:
        return "distance_between", "dimension"
    if "angle" in low or "angular" in low:
        return "angle", "dimension"
    return low or "unknown", "dimension"


def parse_qif_results(qif_path: Path | str) -> dict[str, Any]:
    """Parse a QIF 3.x Results file with physical multi-sample CMM measurements."""
    path = Path(qif_path)
    root = SafeET.parse(path).getroot()
    units = _primary_units(root)
    scale = _to_mm(1.0, units.get("linear", "mm"))

    # 1. Feature Definitions -> Nominals -> Items
    f_defs: dict[str, dict[str, Any]] = {}
    f_noms: dict[str, dict[str, Any]] = {}
    f_items: dict[str, dict[str, Any]] = {}

    for node in root.iter():
        tag = local_name(node)
        nid = node.attrib.get("id", "")
        if not nid:
            continue
        if tag.endswith("FeatureDefinition"):
            diam = _float_or_none(_deep_text(node, "Diameter"))
            width = _float_or_none(_deep_text(node, "Width"))
            length = _float_or_none(_deep_text(node, "Length"))
            f_defs[nid] = {
                "id": nid,
                "type": tag,
                "internal_external": _deep_text(node, "InternalExternal"),
                "diameter_mm": diam * scale if diam is not None else None,
                "width_mm": width * scale if width is not None else None,
                "length_mm": length * scale if length is not None else None,
            }
        elif tag.endswith("FeatureNominal"):
            def_id = _text(node, "FeatureDefinitionId")
            loc = _vec3(_deep_text(node, "AxisPoint") or _deep_text(node, "Location") or _deep_text(node, "StartPoint"))
            direction = _vec3(_deep_text(node, "Direction") or _deep_text(node, "Normal") or _deep_text(node, "Vector"))
            f_noms[nid] = {
                "id": nid,
                "type": tag,
                "definition_id": def_id,
                "name": _text(node, "Name"),
                "nominal_point_mm": [v * scale for v in loc] if loc else None,
                "nominal_direction": direction,
            }
        elif tag.endswith("FeatureItem"):
            nom_id = _text(node, "FeatureNominalId")
            f_items[nid] = {
                "id": nid,
                "type": tag,
                "nominal_id": nom_id,
                "name": _text(node, "FeatureName") or _text(node, "Name"),
            }

    # 2. Characteristic Definitions -> Nominals -> Items
    c_defs: dict[str, dict[str, Any]] = {}
    c_noms: dict[str, dict[str, Any]] = {}
    c_items: dict[str, dict[str, Any]] = {}

    for node in root.iter():
        tag = local_name(node)
        nid = node.attrib.get("id", "")
        if not nid:
            continue
        if tag.endswith("CharacteristicDefinition"):
            kind, category = _normalize_kind(tag)
            tol_val = _float_or_none(_deep_text(node, "ToleranceValue"))
            max_val = _float_or_none(_deep_text(node, "MaxValue"))
            min_val = _float_or_none(_deep_text(node, "MinValue"))
            # Note: PLATE Perpendicularity1 has ToleranceValue=-0.13 in source XML; zone width is abs()
            zone_mm: float | None = None
            upper_mm: float | None = None
            lower_mm: float | None = None
            if tol_val is not None and abs(tol_val) > 0:
                zone_mm = abs(tol_val) * scale
            elif max_val is not None and min_val is not None:
                upper_mm = max_val * scale
                lower_mm = min_val * scale
                zone_mm = abs(upper_mm - lower_mm)
            c_defs[nid] = {
                "id": nid,
                "type": tag,
                "name": _text(node, "Name"),
                "kind": kind,
                "category": category,
                "tolerance_zone_mm": zone_mm,
                "upper_tol_mm": upper_mm,
                "lower_tol_mm": lower_mm,
                "drf_id": _text(node, "DatumReferenceFrameId") or None,
                "material_condition": _text(node, "MaterialCondition") or "NONE",
            }
        elif tag.endswith("CharacteristicNominal"):
            def_id = _text(node, "CharacteristicDefinitionId")
            tval = _float_or_none(_text(node, "TargetValue"))
            c_noms[nid] = {
                "id": nid,
                "type": tag,
                "definition_id": def_id,
                "name": _text(node, "Name"),
                "target_value_mm": tval * scale if tval is not None else None,
            }
        elif tag.endswith("CharacteristicItem"):
            nom_id = _text(node, "CharacteristicNominalId")
            feat_item_ids: list[str] = []
            f_container = next((c for c in node if local_name(c) == "FeatureItemIds"), None)
            if f_container is not None:
                feat_item_ids = [(x.text or "").strip() for x in f_container.iter() if local_name(x) == "Id" and (x.text or "").strip()]
            c_items[nid] = {
                "id": nid,
                "type": tag,
                "nominal_id": nom_id,
                "name": _text(node, "Name"),
                "feature_item_ids": feat_item_ids,
            }

    # 3. MeasurementResults samples
    mr_nodes = [n for n in root.iter() if local_name(n) == "MeasurementResults"]
    item_measurements: dict[str, list[dict[str, Any]]] = defaultdict(list)
    feature_measurements_by_sample: list[list[dict[str, Any]]] = []

    for sample_idx, mr in enumerate(mr_nodes, start=1):
        sample_id = mr.attrib.get("id", str(sample_idx))
        # Measured features in this sample (for 3D coordinates and spatial correlation)
        f_meas_map: dict[str, dict[str, Any]] = {}
        sample_f_rows: list[dict[str, Any]] = []
        mf_container = next((c for c in mr.iter() if local_name(c) == "MeasuredFeatures"), None)
        if mf_container is not None:
            for fm in mf_container.iter():
                fm_tag = local_name(fm)
                if not fm_tag.endswith("FeatureMeasurement"):
                    continue
                fi_id = _text(fm, "FeatureItemId")
                pt = _vec3(_deep_text(fm, "AxisPoint") or _deep_text(fm, "Location") or _deep_text(fm, "StartPoint"))
                diam = _float_or_none(_text(fm, "Diameter"))
                width = _float_or_none(_text(fm, "Width"))
                length = _float_or_none(_text(fm, "Length"))
                fi_info = f_items.get(fi_id, {})
                fn_info = f_noms.get(fi_info.get("nominal_id", ""), {})
                fd_info = f_defs.get(fn_info.get("definition_id", ""), {})
                nom_diam = fd_info.get("diameter_mm")
                rec = {
                    "sample_index": sample_idx,
                    "feature_item_id": fi_id,
                    "feature_name": fi_info.get("name", ""),
                    "feature_type": fm_tag,
                    "point_mm": [v * scale for v in pt] if pt else fn_info.get("nominal_point_mm"),
                    "measured_diameter_mm": diam * scale if diam is not None else None,
                    "nominal_diameter_mm": nom_diam,
                    "diameter_signed_error_mm": (
                        (diam * scale - nom_diam)
                        if (diam is not None and nom_diam is not None)
                        else None
                    ),
                    "measured_width_mm": width * scale if width is not None else None,
                    "nominal_width_mm": fd_info.get("width_mm"),
                    "measured_length_mm": length * scale if length is not None else None,
                    "nominal_length_mm": fd_info.get("length_mm"),
                }
                f_meas_map[fi_id] = rec
                sample_f_rows.append(rec)
        feature_measurements_by_sample.append(sample_f_rows)

        mc_container = next((c for c in mr.iter() if local_name(c) == "CharacteristicMeasurements"), None)
        if mc_container is None:
            continue
        for cm in mc_container:
            cm_tag = local_name(cm)
            if not cm_tag.endswith("CharacteristicMeasurement"):
                continue
            ci_id = _text(cm, "CharacteristicItemId")
            val = _float_or_none(_text(cm, "Value"))
            status = _deep_text(cm, "CharacteristicStatusEnum", "UNKNOWN").upper()
            if val is None or ci_id not in c_items:
                continue
            item_measurements[ci_id].append(
                {
                    "sample_index": sample_idx,
                    "sample_qif_id": sample_id,
                    "value_mm": val * scale,
                    "status": status,
                }
            )

    # 4. Aggregate by CharacteristicDefinition and CharacteristicItem
    characteristic_items_summary: list[dict[str, Any]] = []
    grouped_by_def: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ci_id, ci in c_items.items():
        cn = c_noms.get(ci["nominal_id"], {})
        cd = c_defs.get(cn.get("definition_id", ""), {})
        samples = item_measurements.get(ci_id, [])
        if not samples or not cd:
            continue
        zone_mm = cd.get("tolerance_zone_mm")
        if zone_mm is None or zone_mm <= 0:
            continue
        vals = np.array([s["value_mm"] for s in samples], dtype=float)
        target = cn.get("target_value_mm")
        # In NIST QIF 3.0 Results (e.g. BOX DIAMETER7), counterbore FeatureItems (11.0 mm)
        # and clearance-hole FeatureItems (6.6 mm) can share one CharacteristicNominal.
        # Use the linked FeatureDefinition's exact nominal dimension when available.
        for fi_id in ci.get("feature_item_ids", []):
            fi_obj = f_items.get(fi_id, {})
            fn_obj = f_noms.get(fi_obj.get("nominal_id", ""), {})
            fd_obj = f_defs.get(fn_obj.get("definition_id", ""), {})
            if cd["kind"] == "diameter" and fd_obj.get("diameter_mm") is not None:
                target = float(fd_obj["diameter_mm"])
                break
            if cd["kind"] == "radius" and fd_obj.get("diameter_mm") is not None:
                target = 0.5 * float(fd_obj["diameter_mm"])
                break
            if cd["kind"] == "width" and fd_obj.get("width_mm") is not None:
                target = float(fd_obj["width_mm"])
                break
            if cd["kind"] == "length" and fd_obj.get("length_mm") is not None:
                target = float(fd_obj["length_mm"])
                break
        category = cd["category"]
        if category == "dimension" and target is not None:
            signed_devs = vals - float(target)
            abs_errors = np.abs(signed_devs)
            upper = cd.get("upper_tol_mm")
            lower = cd.get("lower_tol_mm")
            if upper is not None and lower is not None:
                tol_pass = (signed_devs >= lower - 1e-9) & (signed_devs <= upper + 1e-9)
            else:
                tol_pass = abs_errors <= 0.5 * zone_mm + 1e-9
        else:
            signed_devs = vals.copy()
            abs_errors = np.abs(vals)
            tol_pass = vals <= zone_mm + 1e-9

        cmm_pass = np.array(
            [s["status"] == "PASS" if s["status"] in {"PASS", "FAIL"} else bool(tp) for s, tp in zip(samples, tol_pass)],
            dtype=bool,
        )
        # Resolve 3D coordinate of first linked feature item
        pt_mm = None
        for fi_id in ci.get("feature_item_ids", []):
            for sample_f_rows in feature_measurements_by_sample:
                match_f = next((r for r in sample_f_rows if r["feature_item_id"] == fi_id and r.get("point_mm")), None)
                if match_f:
                    pt_mm = match_f["point_mm"]
                    break
            if pt_mm:
                break

        row = {
            "characteristic_item_id": ci_id,
            "characteristic_definition_id": cd["id"],
            "characteristic_nominal_id": cn.get("id"),
            "item_name": ci["name"],
            "definition_name": cd["name"] or cn.get("name") or ci["name"],
            "kind": cd["kind"],
            "category": category,
            "target_value_mm": target,
            "tolerance_zone_mm": zone_mm,
            "upper_tol_mm": cd.get("upper_tol_mm"),
            "lower_tol_mm": cd.get("lower_tol_mm"),
            "sample_count": len(vals),
            "feature_point_mm": pt_mm,
            "measured_values_mm": vals.tolist(),
            "signed_deviations_mm": signed_devs.tolist(),
            "abs_errors_mm": abs_errors.tolist(),
            "pass_flags": cmm_pass.tolist(),
            "pass_rate": float(np.mean(cmm_pass)),
            "mean_value_mm": float(np.mean(vals)),
            "std_value_mm": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "mean_signed_dev_um": float(np.mean(signed_devs) * 1000.0),
            "std_signed_dev_um": float(np.std(signed_devs, ddof=1) * 1000.0) if len(vals) > 1 else 0.0,
            "mean_abs_error_um": float(np.mean(abs_errors) * 1000.0),
            "median_abs_error_um": float(np.median(abs_errors) * 1000.0),
            "iqr_abs_error_um": float((np.percentile(abs_errors, 75) - np.percentile(abs_errors, 25)) * 1000.0),
        }
        characteristic_items_summary.append(row)
        grouped_by_def[cd["id"]].append(row)

    # Definition-level pooled summaries
    definitions_summary: list[dict[str, Any]] = []
    for def_id, items in grouped_by_def.items():
        cd = c_defs[def_id]
        pooled_signed = np.concatenate([np.asarray(it["signed_deviations_mm"], dtype=float) for it in items])
        pooled_abs = np.concatenate([np.asarray(it["abs_errors_mm"], dtype=float) for it in items])
        pooled_pass = np.concatenate([np.asarray(it["pass_flags"], dtype=bool) for it in items])
        definitions_summary.append(
            {
                "characteristic_definition_id": def_id,
                "name": items[0]["definition_name"],
                "kind": cd["kind"],
                "category": cd["category"],
                "target_value_mm": items[0]["target_value_mm"],
                "tolerance_zone_mm": cd["tolerance_zone_mm"],
                "upper_tol_mm": cd.get("upper_tol_mm"),
                "lower_tol_mm": cd.get("lower_tol_mm"),
                "item_count": len(items),
                "total_measurements": int(len(pooled_signed)),
                "pass_rate": float(np.mean(pooled_pass)),
                "mean_signed_dev_um": float(np.mean(pooled_signed) * 1000.0),
                "std_signed_dev_um": float(np.std(pooled_signed, ddof=1) * 1000.0) if len(pooled_signed) > 1 else 0.0,
                "mean_abs_error_um": float(np.mean(pooled_abs) * 1000.0),
                "std_abs_error_um": float(np.std(pooled_abs, ddof=1) * 1000.0) if len(pooled_abs) > 1 else 0.0,
                "median_abs_error_um": float(np.median(pooled_abs) * 1000.0),
                "signed_deviations_mm": pooled_signed.tolist(),
                "abs_errors_mm": pooled_abs.tolist(),
            }
        )

    # Empirical spatial autocorrelation across cylindrical features with 3D coordinates
    spatial_pairs = _compute_empirical_spatial_correlation(feature_measurements_by_sample)

    return {
        "schema": "CAT-M-QIF-Results-Empirical/1.0",
        "source_file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "physical_sample_count": len(mr_nodes),
        "characteristic_definition_count": len(definitions_summary),
        "characteristic_item_count": len(characteristic_items_summary),
        "total_characteristic_measurements": int(sum(it["sample_count"] for it in characteristic_items_summary)),
        "definitions": definitions_summary,
        "items": characteristic_items_summary,
        "spatial_correlation": spatial_pairs,
    }


def _compute_empirical_spatial_correlation(
    feature_measurements_by_sample: list[list[dict[str, Any]]]
) -> dict[str, Any]:
    """Compute pairwise spatial correlation of signed diameter errors vs 3D Euclidean distance."""
    # Collect features that have both 3D point and diameter_signed_error_mm across all samples
    by_fid: dict[str, dict[str, Any]] = {}
    num_samples = len(feature_measurements_by_sample)
    if num_samples < 5:
        return {"available": False, "reason": "Insufficient sample count"}

    for s_idx, rows in enumerate(feature_measurements_by_sample):
        for r in rows:
            fid = r["feature_item_id"]
            pt = r.get("point_mm")
            err = r.get("diameter_signed_error_mm")
            if not fid or pt is None or err is None:
                continue
            rec = by_fid.setdefault(fid, {"point_mm": pt, "errors": {}})
            rec["errors"][s_idx] = float(err)

    usable = [
        (fid, np.asarray(info["point_mm"], dtype=float), np.array([info["errors"][i] for i in range(num_samples)], dtype=float))
        for fid, info in by_fid.items()
        if len(info["errors"]) == num_samples and np.std([info["errors"][i] for i in range(num_samples)]) > 1e-9
    ]
    if len(usable) < 3:
        return {"available": False, "reason": "Fewer than 3 spatially indexed variable features"}

    distances: list[float] = []
    correlations: list[float] = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            dist = float(np.linalg.norm(usable[i][1] - usable[j][1]))
            corr = float(np.corrcoef(usable[i][2], usable[j][2])[0, 1])
            if math.isfinite(dist) and math.isfinite(corr):
                distances.append(dist)
                correlations.append(corr)

    if not distances:
        return {"available": False, "reason": "No finite feature pairs"}

    d_arr = np.asarray(distances, dtype=float)
    c_arr = np.asarray(correlations, dtype=float)
    # Fit exponential / Gaussian decay length l_hat: rho(r) ~ rho_0 * exp(-r^2 / (2 * l^2))
    best_l = 35.0
    best_r0 = 0.6
    best_mse = float("inf")
    for l_cand in np.linspace(8.0, 150.0, 143):
        basis = np.exp(-0.5 * (d_arr / l_cand) ** 2)
        denom = float(np.dot(basis, basis))
        r0 = float(np.clip(np.dot(basis, c_arr) / max(denom, 1e-12), 0.05, 1.0))
        mse = float(np.mean((c_arr - r0 * basis) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_l = float(l_cand)
            best_r0 = r0

    # Binned profile
    bins = np.linspace(0.0, float(np.max(d_arr)) + 1e-6, 6)
    binned = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (d_arr >= b0) & (d_arr < b1)
        if np.any(mask):
            binned.append(
                {
                    "distance_center_mm": round(0.5 * (b0 + b1), 2),
                    "mean_correlation": round(float(np.mean(c_arr[mask])), 4),
                    "sem_correlation": round(float(np.std(c_arr[mask]) / math.sqrt(int(np.sum(mask)))), 4),
                    "pair_count": int(np.sum(mask)),
                }
            )

    return {
        "available": True,
        "feature_count": len(usable),
        "pair_count": len(distances),
        "estimated_correlation_length_mm": round(best_l, 2),
        "zero_lag_shared_correlation": round(best_r0, 4),
        "fit_rmse": round(math.sqrt(best_mse), 4),
        "distances_mm": [round(float(x), 3) for x in d_arr],
        "correlations": [round(float(x), 4) for x in c_arr],
        "binned_profile": binned,
    }
