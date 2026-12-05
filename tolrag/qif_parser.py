from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from defusedxml import ElementTree as SafeET


QIF_NAMESPACE = "http://qifstandards.org/xsd/qif3"


def local_name(element_or_tag: Any) -> str:
    tag = element_or_tag.tag if hasattr(element_or_tag, "tag") else str(element_or_tag)
    return tag.rsplit("}", 1)[-1]


def _children(node: Any, name: str | None = None) -> list[Any]:
    values = list(node)
    return values if name is None else [item for item in values if local_name(item) == name]


def _first(node: Any, name: str, deep: bool = True) -> Any | None:
    values = node.iter() if deep else list(node)
    return next((item for item in values if local_name(item) == name), None)


def _text(node: Any, name: str, default: str = "") -> str:
    item = _first(node, name)
    return ((item.text or "").strip() if item is not None else default)


def _number(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _numbers(value: Any) -> list[float]:
    return [float(item) for item in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", str(value))]


def _ids_in(node: Any, container: str) -> list[int]:
    parent = _first(node, container)
    if parent is None:
        return []
    result: list[int] = []
    for item in parent.iter():
        if local_name(item) == "Id" and (item.text or "").strip().isdigit():
            result.append(int((item.text or "").strip()))
    return result


def _direct_id(node: Any, name: str) -> int | None:
    item = _first(node, name)
    text = (item.text or "").strip() if item is not None else ""
    return int(text) if text.isdigit() else None


def _primary_units(root: Any) -> dict[str, str]:
    primary = _first(root, "PrimaryUnits")
    if primary is None:
        return {"linear": "mm", "pmi_linear": "mm", "angular": "degree"}

    def unit(container: str, fallback: str) -> str:
        node = _first(primary, container)
        return _text(node, "UnitName", fallback) if node is not None else fallback

    return {
        "linear": unit("LinearUnit", "mm"),
        "pmi_linear": unit("PMILinearUnit", unit("LinearUnit", "mm")),
        "angular": unit("PMIAngularUnit", "degree"),
    }


def _to_mm(value: float, unit: str) -> float:
    factors = {
        "mm": 1.0,
        "millimeter": 1.0,
        "millimetre": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "um": 0.001,
        "µm": 0.001,
        "inch": 25.4,
        "in": 25.4,
        "mil": 0.0254,
        "ft": 304.8,
    }
    return value * factors.get(unit.strip().lower(), 1.0)


def _selected_fields(node: Any) -> dict[str, Any]:
    wanted = {
        "InternalExternal",
        "Diameter",
        "Radius",
        "Length",
        "Width",
        "Depth",
        "Height",
        "Angle",
        "TaperAngle",
        "DiameterBottom",
        "DiameterTop",
        "BottomEnum",
        "SlotEndEnum",
        "MaterialCondition",
        "ExtentEnum",
        "TargetValue",
        "ToleranceValue",
        "UpperTolerance",
        "LowerTolerance",
        "MaximumValue",
        "MinimumValue",
    }
    result: dict[str, Any] = {}
    for item in node.iter():
        name = local_name(item)
        text = (item.text or "").strip()
        if name not in wanted or not text:
            continue
        numeric = _number(text)
        value: Any = numeric if numeric is not None else text
        key = name
        if key in result:
            previous = result[key]
            result[key] = previous + [value] if isinstance(previous, list) else [previous, value]
        else:
            result[key] = value
    return result


def _feature_type(qif_type: str, definition: dict[str, Any]) -> str:
    stem = qif_type.removesuffix("FeatureNominal").removesuffix("FeatureDefinition")
    internal = str(definition.get("InternalExternal", "")).upper()
    bottom = str(definition.get("BottomEnum", "")).upper()
    end_type = str(definition.get("SlotEndEnum", "")).upper()
    if stem == "Cylinder":
        if internal == "INTERNAL":
            return "through_hole" if bottom == "THROUGH" else "blind_hole"
        return "external_cylinder"
    if stem in {"OppositeParallelPlanes", "OppositeAngledPlanes"}:
        if internal == "INTERNAL":
            if bottom == "THROUGH" or end_type == "OPEN":
                return "rectangular_through_slot"
            return "rectangular_blind_slot"
        return "width_feature"
    aliases = {
        "Plane": "planar_face",
        "Cone": "conical_surface",
        "Sphere": "spherical_surface",
        "Torus": "toroidal_surface",
        "Circle": "circular_feature",
        "Line": "linear_feature",
        "Point": "point_feature",
        "OtherNonShape": "composite_surface",
    }
    if stem in aliases:
        return aliases[stem]
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower() or "qif_feature"


def _characteristic_category(qif_type: str) -> str:
    stem = qif_type.removesuffix("CharacteristicNominal").removesuffix(
        "CharacteristicDefinition"
    )
    lowered = stem.lower()
    if any(token in lowered for token in ("roughness", "surfacefinish", "texture")):
        return "surface_roughness"
    gdt = (
        "position",
        "flatness",
        "straightness",
        "circularity",
        "cylindricity",
        "profile",
        "parallelism",
        "perpendicularity",
        "angularity",
        "runout",
        "concentricity",
        "symmetry",
    )
    return "gdt" if any(token in lowered for token in gdt) else "dimension"


def _audit(root: Any) -> dict[str, Any]:
    ids = [item.attrib["id"] for item in root.iter() if "id" in item.attrib]
    duplicate_ids = sorted(key for key, count in Counter(ids).items() if count > 1)
    known = set(ids)
    referenced: list[str] = []
    count_mismatches: list[dict[str, Any]] = []
    for node in root.iter():
        name = local_name(node)
        text = (node.text or "").strip()
        if (name == "Id" or name.endswith("Id")) and text.isdigit():
            referenced.append(text)
        declared = node.attrib.get("n")
        if declared and declared.isdigit() and int(declared) != len(list(node)):
            count_mismatches.append(
                {"element": name, "declared": int(declared), "actual": len(list(node))}
            )
    dangling = sorted(set(referenced) - known, key=lambda value: int(value))
    namespace = root.tag.split("}", 1)[0].lstrip("{") if "}" in root.tag else ""
    errors: list[str] = []
    warnings: list[str] = []
    if local_name(root) != "QIFDocument":
        errors.append("根节点不是 QIFDocument")
    if namespace != QIF_NAMESPACE:
        warnings.append(f"命名空间不是 QIF 3.0 标准命名空间：{namespace or 'none'}")
    if duplicate_ids:
        errors.append(f"发现 {len(duplicate_ids)} 个重复持久 ID")
    if dangling:
        warnings.append(f"发现 {len(dangling)} 个未解析的内部 ID 引用")
    if count_mismatches:
        warnings.append(f"发现 {len(count_mismatches)} 个 n 计数与子节点数量不一致")
    return {
        "well_formed_xml": True,
        "structural_status": "valid" if not errors else "invalid",
        "errors": errors,
        "warnings": warnings,
        "namespace": namespace,
        "persistent_id_count": len(ids),
        "duplicate_ids": duplicate_ids[:30],
        "dangling_references": dangling[:30],
        "count_mismatches": count_mismatches[:30],
        "xsd_validation": "not_run; use the official DMSC validator for release conformance",
    }


def _surface_index(root: Any) -> tuple[dict[int, str], dict[int, dict[str, Any]]]:
    surfaces: dict[int, str] = {}
    details: dict[int, dict[str, Any]] = {}
    surface_set = _first(root, "SurfaceSet")
    if surface_set is not None:
        for node in list(surface_set):
            raw_id = node.attrib.get("id", "")
            if not raw_id.isdigit():
                continue
            surface_id = int(raw_id)
            qif_type = local_name(node)
            surfaces[surface_id] = qif_type.removesuffix("23").lower()
            if qif_type == 'Revolution23' and len(node) and node[0].attrib.get('form') == 'CYLINDER':
                surfaces[surface_id] = 'cylinder'
            details[surface_id] = {"qif_type": qif_type, **_selected_fields(node)}

    face_info: dict[int, dict[str, Any]] = {}
    for face in root.iter():
        if local_name(face) != "Face" or not face.attrib.get("id", "").isdigit():
            continue
        face_id = int(face.attrib["id"])
        surface_refs = _ids_in(face, "Surface")
        surface_id = surface_refs[0] if surface_refs else None
        face_info[face_id] = {
            "face_id": face_id,
            "surface_id": surface_id,
            "surface_type": surfaces.get(surface_id or -1, "unknown"),
            "turned": face.attrib.get("turned", "false").lower() in {"true", "1"},
            "color": _numbers(face.attrib.get("color", ""))[:3],
            "loop_ids": _ids_in(face, "LoopIds"),
        }
    return surfaces, face_info


def _datum_model(root: Any, features_by_id: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
    datums: list[dict[str, Any]] = []
    datum_by_id: dict[int, dict[str, Any]] = {}
    for node in root.iter():
        if local_name(node) != "DatumDefinition" or not node.attrib.get("id", "").isdigit():
            continue
        datum_id = int(node.attrib["id"])
        feature_ids = _ids_in(node, "FeatureNominalIds")
        record = {
            "datum_definition_id": datum_id,
            "label": _text(node, "DatumLabel", f"D{datum_id}"),
            "feature_nominal_ids": feature_ids,
            "face_ids": sorted(
                {face for feature_id in feature_ids for face in features_by_id.get(feature_id, {}).get("face_ids", [])}
            ),
        }
        datums.append(record)
        datum_by_id[datum_id] = record

    frames: list[dict[str, Any]] = []
    frame_by_id: dict[int, dict[str, Any]] = {}
    for node in root.iter():
        if local_name(node) != "DatumReferenceFrame" or not node.attrib.get("id", "").isdigit():
            continue
        frame_id = int(node.attrib["id"])
        ordered: list[dict[str, Any]] = []
        datums_node = _first(node, "Datums", deep=False)
        for datum in list(datums_node) if datums_node is not None else []:
            definition_id = _direct_id(datum, "DatumDefinitionId")
            source = datum_by_id.get(definition_id or -1, {})
            ordered.append(
                {
                    "precedence": _text(datum, "PrecedenceEnum", "UNSPECIFIED"),
                    "datum_definition_id": definition_id,
                    "label": source.get("label", f"D{definition_id}"),
                    "material_modifier": _text(datum, "MaterialModifier", "NONE"),
                    "feature_nominal_ids": source.get("feature_nominal_ids", []),
                    "face_ids": source.get("face_ids", []),
                }
            )
            compound = _first(datum, 'CompoundDatum', deep=False)
            if compound is not None:
                components = []
                for component in list(compound):
                    cid = _direct_id(component, 'DatumDefinitionId')
                    record = datum_by_id.get(cid or -1, {})
                    components.append({'datum_definition_id': cid,
                        'label': record.get('label', 'UNRESOLVED'),
                        'material_modifier': _text(component, 'MaterialModifier', 'NONE'),
                        'feature_nominal_ids': record.get('feature_nominal_ids', []),
                        'face_ids': record.get('face_ids', [])})
                ordered[-1].update(datum_definition_id=None, datum_components=components,
                    label='-'.join(item['label'] for item in components), material_modifier='NONE',
                    face_ids=sorted({face for item in components for face in item['face_ids']}),
                    feature_nominal_ids=sorted({fid for item in components for fid in item['feature_nominal_ids']}))
        record = {
            "datum_reference_frame_id": frame_id,
            "sequence": ordered,
            "label": "-".join(item["label"] for item in ordered),
        }
        frames.append(record)
        frame_by_id[frame_id] = record
    return datums, frames, frame_by_id


def parse_qif(path: Path | str) -> dict[str, Any]:
    """Parse a QIF 3.x MBD into an auditable manufacturing-oriented model.

    QIF references are followed directly: CharacteristicNominal ->
    FeatureNominal -> EntityInternalIds -> topology Face.  No statistical
    2D/3D matching step is used.
    """

    source = Path(path)
    if source.suffix.lower() not in {".qif", ".xml"}:
        raise ValueError("仅支持 QIF/XML 文件")
    if source.stat().st_size > 250 * 1024 * 1024:
        raise ValueError("QIF 文件超过 250 MB 安全上限")
    try:
        root = SafeET.parse(source).getroot()
    except Exception as exc:
        raise ValueError(f"QIF XML 解析失败：{type(exc).__name__}: {exc}") from exc

    validation = _audit(root)
    if validation["structural_status"] == "invalid":
        raise ValueError("QIF 结构校验失败：" + "；".join(validation["errors"]))

    units = _primary_units(root)
    _, face_info = _surface_index(root)
    definitions: dict[int, dict[str, Any]] = {}
    for node in root.iter():
        name = local_name(node)
        raw_id = node.attrib.get("id", "")
        if name.endswith("FeatureDefinition") and raw_id.isdigit():
            definitions[int(raw_id)] = {
                "qif_definition_id": int(raw_id),
                "qif_definition_type": name,
                **_selected_fields(node),
            }

    features: list[dict[str, Any]] = []
    features_by_id: dict[int, dict[str, Any]] = {}
    for node in root.iter():
        name = local_name(node)
        raw_id = node.attrib.get("id", "")
        if not name.endswith("FeatureNominal") or not raw_id.isdigit():
            continue
        nominal_id = int(raw_id)
        definition_id = _direct_id(node, "FeatureDefinitionId")
        definition = definitions.get(definition_id or -1, {})
        face_ids = _ids_in(node, "EntityInternalIds")
        dimensions = {
            key: value
            for key, value in definition.items()
            if key
            in {
                "Diameter",
                "Radius",
                "Length",
                "Width",
                "Depth",
                "Height",
                "Angle",
                "TaperAngle",
                "DiameterBottom",
                "DiameterTop",
            }
        }
        record = {
            "feature_id": f"QF-{nominal_id}",
            "qif_nominal_id": nominal_id,
            "qif_nominal_type": name,
            "qif_definition_id": definition_id,
            "qif_definition_type": definition.get("qif_definition_type"),
            "name": _text(node, "Name", f"QIF feature {nominal_id}"),
            "feature_type": _feature_type(name, definition),
            "face_ids": face_ids,
            "surface_types": sorted(
                {face_info.get(face_id, {}).get("surface_type", "unknown") for face_id in face_ids}
            ),
            "dimensions": dimensions,
            "definition": definition,
            "location": _numbers(_text(node, "Location"))[:3],
            "axis_point": _numbers(_text(node, "AxisPoint"))[:3],
            "axis_direction": _numbers(_text(node, "Direction"))[:3],
            "characteristic_ids": [],
            "provenance": {
                "method": "QIF semantic reference",
                "chain": [
                    f"FeatureNominal@id={nominal_id}",
                    f"FeatureDefinitionId={definition_id}",
                    f"EntityInternalIds={face_ids}",
                ],
            },
        }
        features.append(record)
        features_by_id[nominal_id] = record

    datums, frames, frame_by_id = _datum_model(root, features_by_id)

    characteristic_definitions: dict[int, tuple[str, Any]] = {}
    for node in root.iter():
        name = local_name(node)
        raw_id = node.attrib.get("id", "")
        if name.endswith("CharacteristicDefinition") and raw_id.isdigit():
            characteristic_definitions[int(raw_id)] = (name, node)

    annotations: list[dict[str, Any]] = []
    for node in root.iter():
        qif_type = local_name(node)
        raw_id = node.attrib.get("id", "")
        if not qif_type.endswith("CharacteristicNominal") or not raw_id.isdigit():
            continue
        nominal_id = int(raw_id)
        definition_id = _direct_id(node, "CharacteristicDefinitionId")
        definition_type, definition_node = characteristic_definitions.get(
            definition_id or -1, (qif_type.replace("Nominal", "Definition"), node)
        )
        feature_ids = _ids_in(node, "FeatureNominalIds")
        target_features = [features_by_id[item] for item in feature_ids if item in features_by_id]
        target_face_ids = sorted({face for item in target_features for face in item["face_ids"]})
        for feature in target_features:
            feature["characteristic_ids"].append(nominal_id)

        tolerance_items: list[dict[str, Any]] = []
        for candidate in definition_node.iter():
            candidate_name = local_name(candidate)
            if "Tolerance" not in candidate_name and candidate_name not in {
                "MaximumValue",
                "MinimumValue",
            }:
                continue
            value = _number((candidate.text or "").strip())
            if value is None:
                continue
            unit = candidate.attrib.get("linearUnit", units["pmi_linear"])
            tolerance_items.append(
                {
                    "kind": candidate_name,
                    "value": value,
                    "unit": unit,
                    "value_mm": round(_to_mm(value, unit), 10),
                }
            )
        target_node = _first(node, "TargetValue")
        target_value = _number((target_node.text or "").strip()) if target_node is not None else None
        target_unit = target_node.attrib.get("linearUnit", units["pmi_linear"]) if target_node is not None else None
        frame_id = _direct_id(definition_node, "DatumReferenceFrameId")
        frame = frame_by_id.get(frame_id or -1)
        stem = qif_type.removesuffix("CharacteristicNominal")
        name = _text(node, "Name", stem)
        tolerance_text = ", ".join(
            f"{item['value']:g} {item['unit']}" for item in tolerance_items
        )
        frame_text = f" | DRF {frame['label']}" if frame and frame.get("label") else ""
        raw_text = f"{name}: {tolerance_text or (str(target_value) if target_value is not None else stem)}{frame_text}"
        values = {
            "characteristic_type": stem,
            "tolerances": [f"{item['value']:g} {item['unit']}" for item in tolerance_items],
            "tolerances_mm": [item["value_mm"] for item in tolerance_items],
            "tolerance_details": tolerance_items,
            "target_value": target_value,
            "target_unit": target_unit,
            "target_value_mm": (
                round(_to_mm(target_value, target_unit or units["pmi_linear"]), 10)
                if target_value is not None
                else None
            ),
            "datum_reference_frame_id": frame_id,
            "datum_sequence": (frame or {}).get("sequence", []),
            "material_condition": _text(definition_node, "MaterialCondition", "NONE"),
            "zone_shape": next(
                (
                    local_name(item)
                    for item in definition_node.iter()
                    if local_name(item).endswith("Zone") and local_name(item) != "ZoneShape"
                ),
                None,
            ),
        }
        category = _characteristic_category(qif_type)
        annotations.append(
            {
                "pmi_id": f"QC-{nominal_id}",
                "qif_characteristic_nominal_id": nominal_id,
                "qif_characteristic_nominal_type": qif_type,
                "qif_characteristic_definition_id": definition_id,
                "qif_characteristic_definition_type": definition_type,
                "category": category,
                "name": name,
                "raw_text": raw_text,
                "values": values,
                "target_feature_id": target_features[0]["feature_id"] if len(target_features) == 1 else None,
                "target_feature_ids": [item["feature_id"] for item in target_features],
                "target_face_ids": target_face_ids,
                "mapping_status": "authoritative_qif",
                "confidence": 1.0 if target_features else 0.0,
                "provenance": {
                    "method": "QIF persistent-ID semantic reference",
                    "chain": [
                        f"CharacteristicNominal@id={nominal_id}",
                        f"CharacteristicDefinitionId={definition_id}",
                        f"FeatureNominalIds={feature_ids}",
                        f"EntityInternalIds={target_face_ids}",
                    ],
                    "inference_or_geometric_matching": False,
                },
            }
        )

    part = _first(root, "Part")
    product = {
        "part_id": int(part.attrib["id"]) if part is not None and part.attrib.get("id", "").isdigit() else None,
        "part_name": (part.attrib.get("label") if part is not None else None) or source.stem,
        "model_number": _text(part, "ModelNumber", "") if part is not None else "",
        "source_cad_name": _text(part, "Name", "") if part is not None else "",
        "material": "",
        "units": units,
    }
    surface_counts = Counter(item["surface_type"] for item in face_info.values())
    feature_counts = Counter(item["feature_type"] for item in features)
    category_counts = Counter(item["category"] for item in annotations)
    linked_count = sum(bool(item["target_face_ids"]) for item in annotations)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return {
        "schema": "BIT-QIF-MBD/1.0",
        "source": {
            "filename": source.name,
            "sha256": digest,
            "qif_version": root.attrib.get("versionQIF", "unknown"),
            "qp_id": _text(root, "QPId", ""),
            "id_max": root.attrib.get("idMax"),
        },
        "product": product,
        "validation": validation,
        "faces": [face_info[key] for key in sorted(face_info)],
        "machining_features": features,
        "pmi_annotations": annotations,
        "datum_definitions": datums,
        "datum_reference_frames": frames,
        "statistics": {
            "face_count": len(face_info),
            "surface_type_counts": dict(surface_counts),
            "feature_count": len(features),
            "feature_type_counts": dict(feature_counts),
            "characteristic_count": len(annotations),
            "characteristic_category_counts": dict(category_counts),
            "datum_count": len(datums),
            "datum_reference_frame_count": len(frames),
            "authoritative_link_count": linked_count,
            "unlinked_characteristic_count": len(annotations) - linked_count,
            "semantic_link_coverage": round(linked_count / max(len(annotations), 1), 4),
        },
        "research_semantics": {
            "authoritative_source": "QIF MBD",
            "association_method": "persistent ID references defined in QIF",
            "removed_stage": "2D drawing PMI to STEP face probabilistic mapping",
            "traceability_chain": "CharacteristicNominal -> FeatureNominal -> EntityInternalIds -> Face -> Surface",
        },
    }
