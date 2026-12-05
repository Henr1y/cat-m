from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import AP242_MAX_FILE_MIB


@dataclass(frozen=True)
class StepEntity:
    entity_id: int
    rhs: str
    components: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.components)

    @property
    def references(self) -> list[int]:
        return _refs(self.rhs)

    def args(self, name: str) -> tuple[str, ...] | None:
        return next((args for kind, args in self.components if kind == name), None)


def _split_args(text: str) -> tuple[str, ...]:
    values: list[str] = []
    start = 0
    depth = 0
    quoted = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "'":
            if quoted and index + 1 < len(text) and text[index + 1] == "'":
                index += 2
                continue
            quoted = not quoted
        elif not quoted:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "," and depth == 0:
                values.append(text[start:index].strip())
                start = index + 1
        index += 1
    values.append(text[start:].strip())
    return tuple(values)


def _components(rhs: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    text = rhs.strip()
    base_depth = 1 if text.startswith("(") else 0
    depth = 0
    quoted = False
    index = 0
    result: list[tuple[str, tuple[str, ...]]] = []
    while index < len(text):
        char = text[index]
        if char == "'":
            if quoted and index + 1 < len(text) and text[index + 1] == "'":
                index += 2
                continue
            quoted = not quoted
            index += 1
            continue
        if quoted:
            index += 1
            continue
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth -= 1
            index += 1
            continue
        if depth != base_depth or not (char.isalpha() or char == "_"):
            index += 1
            continue
        end = index + 1
        while end < len(text) and (text[end].isalnum() or text[end] == "_"):
            end += 1
        name = text[index:end].upper()
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "(":
            index = end
            continue
        inner_start = cursor + 1
        inner_depth = 1
        inner_quoted = False
        cursor += 1
        while cursor < len(text) and inner_depth:
            current = text[cursor]
            if current == "'":
                if inner_quoted and cursor + 1 < len(text) and text[cursor + 1] == "'":
                    cursor += 2
                    continue
                inner_quoted = not inner_quoted
            elif not inner_quoted:
                if current == "(":
                    inner_depth += 1
                elif current == ")":
                    inner_depth -= 1
            cursor += 1
        if inner_depth == 0:
            result.append((name, _split_args(text[inner_start : cursor - 1])))
        index = cursor
    return tuple(result)


def _scan_entities(text: str) -> tuple[dict[int, StepEntity], list[int]]:
    entities: dict[int, StepEntity] = {}
    duplicates: list[int] = []
    matcher = re.compile(r"#(\d+)\s*=")
    position = 0
    while True:
        match = matcher.search(text, position)
        if not match:
            break
        entity_id = int(match.group(1))
        cursor = match.end()
        quoted = False
        while cursor < len(text):
            char = text[cursor]
            if char == "'":
                if quoted and cursor + 1 < len(text) and text[cursor + 1] == "'":
                    cursor += 2
                    continue
                quoted = not quoted
            elif char == ";" and not quoted:
                break
            cursor += 1
        if cursor >= len(text):
            break
        rhs = text[match.end() : cursor].strip()
        if entity_id in entities:
            duplicates.append(entity_id)
        entities[entity_id] = StepEntity(entity_id, rhs, _components(rhs))
        position = cursor + 1
    return entities, sorted(set(duplicates))


def _refs(value: str | Iterable[str]) -> list[int]:
    text = " ".join(value) if not isinstance(value, str) else value
    return [int(item) for item in re.findall(r"#(\d+)", text)]


def _strings(value: str | Iterable[str]) -> list[str]:
    text = " ".join(value) if not isinstance(value, str) else value
    return [item.replace("''", "'") for item in re.findall(r"'((?:''|[^'])*)'", text)]


def _first_string(entity: StepEntity, fallback: str = "") -> str:
    values = _strings(entity.rhs)
    return values[0].strip() if values else fallback


def _measure_number(text: str) -> float | None:
    matches = re.findall(
        r"(?:LENGTH|POSITIVE_LENGTH|PLANE_ANGLE|RATIO|PARAMETER)_MEASURE\s*\(\s*([-+]?\d+(?:\.\d*)?(?:E[-+]?\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        matches = re.findall(r"(?<![#\w])([-+]?\d+(?:\.\d*)?(?:E[-+]?\d+)?)", text)
    try:
        return float(matches[0]) if matches else None
    except ValueError:
        return None


def _unit_table(entities: dict[int, StepEntity]) -> tuple[dict[int, str], str]:
    units: dict[int, str] = {}
    for entity in entities.values():
        raw = entity.rhs.upper()
        if "SI_UNIT" in entity.types:
            if ".METRE." in raw:
                if ".MILLI." in raw:
                    units[entity.entity_id] = "mm"
                elif ".CENTI." in raw:
                    units[entity.entity_id] = "cm"
                elif ".MICRO." in raw:
                    units[entity.entity_id] = "um"
                else:
                    units[entity.entity_id] = "m"
            elif ".RADIAN." in raw:
                units[entity.entity_id] = "rad"
        if "CONVERSION_BASED_UNIT" in entity.types:
            labels = [value.upper() for value in _strings(entity.rhs)]
            if any("INCH" in value for value in labels):
                units[entity.entity_id] = "inch"
            elif any("DEGREE" in value for value in labels):
                units[entity.entity_id] = "degree"
    counts = Counter(unit for unit in units.values() if unit in {"mm", "cm", "m", "um", "inch"})
    return units, (counts.most_common(1)[0][0] if counts else "mm")


def _measure(
    entity_id: int, entities: dict[int, StepEntity], units: dict[int, str], default_unit: str
) -> dict[str, Any] | None:
    entity = entities.get(entity_id)
    if entity is None:
        return None
    if not any("MEASURE" in name for name in entity.types):
        return None
    value = _measure_number(entity.rhs)
    if value is None:
        return None
    unit_id = next((ref for ref in reversed(entity.references) if ref in units), None)
    unit = units.get(unit_id or -1, "degree" if "PLANE_ANGLE_MEASURE" in entity.rhs else default_unit)
    result: dict[str, Any] = {"value": value, "unit": unit, "step_entity_id": entity_id}
    factors = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 0.001, "inch": 25.4}
    if unit in factors:
        result["value_mm"] = round(value * factors[unit], 10)
    elif unit == "rad":
        result["value_degree"] = round(value * 57.29577951308232, 10)
    else:
        result["value_degree"] = value
    return result


def _shape_aspect(entity: StepEntity | None) -> bool:
    return bool(entity and any("SHAPE_ASPECT" in name or name == "DATUM_FEATURE" for name in entity.types))


def _semantic_graph(entities: dict[int, StepEntity]) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[tuple[int, int]]]]:
    outgoing: dict[int, list[tuple[int, int]]] = defaultdict(list)
    usages: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for entity in entities.values():
        if "SHAPE_ASPECT_RELATIONSHIP" in entity.types:
            args = entity.args("SHAPE_ASPECT_RELATIONSHIP") or ()
            refs = _refs(args)
            if len(refs) >= 2:
                outgoing[refs[-2]].append((entity.entity_id, refs[-1]))
        usage_type = next(
            (
                name
                for name in (
                    "GEOMETRIC_ITEM_SPECIFIC_USAGE",
                    "ITEM_IDENTIFIED_REPRESENTATION_USAGE",
                )
                if name in entity.types
            ),
            None,
        )
        if usage_type:
            args = entity.args(usage_type) or ()
            refs = _refs(args)
            if len(refs) >= 2:
                aspect = next((ref for ref in refs if _shape_aspect(entities.get(ref))), refs[0])
                target_ids = [
                    ref
                    for ref in refs[refs.index(aspect) + 1 :]
                    if entities.get(ref)
                    and any(
                        token in name
                        for name in entities[ref].types
                        for token in ("FACE", "SURFACE", "CURVE", "EDGE")
                    )
                ]
                for target_id in target_ids or refs[-1:]:
                    usages[aspect].append((entity.entity_id, target_id))
    return outgoing, usages


def _resolve_aspect(
    aspect_id: int,
    outgoing: dict[int, list[tuple[int, int]]],
    usages: dict[int, list[tuple[int, int]]],
) -> list[dict[str, Any]]:
    queue: list[tuple[int, list[int]]] = [(aspect_id, [aspect_id])]
    visited: set[int] = set()
    result: list[dict[str, Any]] = []
    while queue:
        current, chain = queue.pop(0)
        if current in visited or len(chain) > 13:
            continue
        visited.add(current)
        for usage_id, target_id in usages.get(current, []):
            result.append(
                {
                    "shape_aspect_id": aspect_id,
                    "target_step_entity_id": target_id,
                    "entity_chain": chain + [usage_id, target_id],
                }
            )
        for relationship_id, child_id in outgoing.get(current, []):
            queue.append((child_id, chain + [relationship_id, child_id]))
    unique: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
    for item in result:
        key = (item["target_step_entity_id"], tuple(item["entity_chain"]))
        unique[key] = item
    return list(unique.values())


def _face_aliases(
    entities: dict[int, StepEntity], face_bridge: dict[str, Any]
) -> dict[int, list[int]]:
    direct = {
        int(key): [int(value) for value in values]
        for key, values in face_bridge.get("step_entity_to_faces", {}).items()
    }
    aliases = {key: list(values) for key, values in direct.items()}
    for step_id, face_ids in direct.items():
        entity = entities.get(step_id)
        if entity is None or "ADVANCED_FACE" not in entity.types:
            continue
        args = entity.args("ADVANCED_FACE") or ()
        refs = _refs(args)
        if refs:
            surface_id = refs[-1]
            aliases.setdefault(surface_id, [])
            aliases[surface_id] = sorted(set(aliases[surface_id] + face_ids))
    return aliases


def _datum_model(
    entities: dict[int, StepEntity],
    outgoing: dict[int, list[tuple[int, int]]],
    usages: dict[int, list[tuple[int, int]]],
    face_aliases: dict[int, list[int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
    datums: list[dict[str, Any]] = []
    datum_by_id: dict[int, dict[str, Any]] = {}
    relationships: list[tuple[int, int, int]] = []
    for source, values in outgoing.items():
        relationships.extend((rel, source, target) for rel, target in values)
    for entity in entities.values():
        if "DATUM" not in entity.types or "DATUM_FEATURE" in entity.types:
            continue
        strings = _strings(entity.rhs)
        label = strings[-1].strip() if strings else f"D{entity.entity_id}"
        features: list[int] = []
        evidence: list[int] = []
        for relationship_id, source, target in relationships:
            counterpart = None
            if target == entity.entity_id:
                counterpart = source
            elif source == entity.entity_id:
                counterpart = target
            if counterpart is not None and entities.get(counterpart) and "DATUM_FEATURE" in entities[counterpart].types:
                features.append(counterpart)
                evidence.append(relationship_id)
        paths = [path for feature in features for path in _resolve_aspect(feature, outgoing, usages)]
        target_ids = sorted({path["target_step_entity_id"] for path in paths})
        face_ids = sorted({face for target in target_ids for face in face_aliases.get(target, [])})
        record = {
            "datum_id": f"D-{entity.entity_id}",
            "step_datum_entity_id": entity.entity_id,
            "label": label,
            "datum_feature_entity_ids": sorted(set(features)),
            "target_step_entity_ids": target_ids,
            "face_ids": face_ids,
            "mapping_status": "authoritative_ap242" if face_ids else "unresolved",
            "provenance": {
                "relationship_entity_ids": sorted(set(evidence)),
                "semantic_paths": paths,
                "inference_or_geometric_matching": False,
            },
        }
        datums.append(record)
        datum_by_id[entity.entity_id] = record

    frames: list[dict[str, Any]] = []
    frame_by_id: dict[int, dict[str, Any]] = {}

    def reference_record(reference: StepEntity) -> dict[str, Any]:
        datum_id = next((ref for ref in reference.references if ref in datum_by_id), None)
        datum = datum_by_id.get(datum_id or -1, {})
        modifier = 'NONE'
        if '.MAXIMUM_MATERIAL_REQUIREMENT.' in reference.rhs.upper():
            modifier = 'MAXIMUM'
        elif '.LEAST_MATERIAL_REQUIREMENT.' in reference.rhs.upper():
            modifier = 'LEAST'
        return {'step_datum_entity_id': datum_id,
                'label': datum.get('label', 'UNRESOLVED'),
                'face_ids': datum.get('face_ids', []), 'material_modifier': modifier}

    for entity in entities.values():
        if "DATUM_SYSTEM" not in entity.types:
            continue
        compartments = [ref for ref in entity.references if entities.get(ref) and "DATUM_REFERENCE_COMPARTMENT" in entities[ref].types]
        sequence: list[dict[str, Any]] = []
        for index, compartment_id in enumerate(compartments, start=1):
            compartment = entities[compartment_id]
            datum = reference_record(compartment)
            elements = [entities[ref] for ref in compartment.references if ref in entities and
                        'DATUM_REFERENCE_ELEMENT' in entities[ref].types]
            if elements:
                components = [reference_record(element) for element in elements]
                datum = {'step_datum_entity_id': None, 'datum_components': components,
                         'label': '-'.join(item['label'] for item in components),
                         'face_ids': sorted({face for item in components for face in item['face_ids']}),
                         'material_modifier': 'NONE'}
            sequence.append(
                {
                    **datum,
                    "precedence": index,
                    "datum_reference_compartment_id": compartment_id,
                }
            )
        record = {
            "datum_system_id": f"DRF-{entity.entity_id}",
            "step_datum_system_entity_id": entity.entity_id,
            "label": "-".join(item["label"] for item in sequence),
            "sequence": sequence,
        }
        frames.append(record)
        frame_by_id[entity.entity_id] = record
    return datums, frames, frame_by_id


def _target_paths(
    target_aspects: list[int],
    outgoing: dict[int, list[tuple[int, int]]],
    usages: dict[int, list[tuple[int, int]]],
    face_aliases: dict[int, list[int]],
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    paths = [path for aspect in target_aspects for path in _resolve_aspect(aspect, outgoing, usages)]
    target_ids = sorted({item["target_step_entity_id"] for item in paths})
    face_ids = sorted({face for target in target_ids for face in face_aliases.get(target, [])})
    for path in paths:
        path["aagnet_face_ids"] = face_aliases.get(path["target_step_entity_id"], [])
    return paths, target_ids, face_ids


def _dimension_annotations(
    entities: dict[int, StepEntity],
    units: dict[int, str],
    default_unit: str,
    outgoing: dict[int, list[tuple[int, int]]],
    usages: dict[int, list[tuple[int, int]]],
    face_aliases: dict[int, list[int]],
) -> list[dict[str, Any]]:
    plus_minus: dict[int, int] = {}
    for entity in entities.values():
        if "PLUS_MINUS_TOLERANCE" in entity.types and len(entity.references) >= 2:
            plus_minus[entity.references[-1]] = entity.references[0]
    dimension_measures: dict[int, list[int]] = defaultdict(list)
    for entity in entities.values():
        if "DIMENSIONAL_CHARACTERISTIC_REPRESENTATION" not in entity.types:
            continue
        refs = entity.references
        if len(refs) < 2:
            continue
        dimension_id, representation_id = refs[0], refs[1]
        representation = entities.get(representation_id)
        if representation:
            dimension_measures[dimension_id].extend(
                ref
                for ref in representation.references
                if _measure(ref, entities, units, default_unit)
            )
    annotations: list[dict[str, Any]] = []
    for entity in entities.values():
        dimension_types = [
            name
            for name in entity.types
            if name.endswith("_SIZE") or name.endswith("_LOCATION")
        ]
        if not dimension_types:
            continue
        kind = next((name for name in dimension_types if name not in {"DIMENSIONAL_SIZE", "DIMENSIONAL_LOCATION"}), dimension_types[-1])
        target_aspects = [ref for ref in entity.references if _shape_aspect(entities.get(ref))]
        measure_ids = [ref for ref in entity.references if _measure(ref, entities, units, default_unit)]
        measure_ids.extend(dimension_measures.get(entity.entity_id, []))
        measure_ids = list(dict.fromkeys(measure_ids))
        measures = [_measure(ref, entities, units, default_unit) for ref in measure_ids]
        measures = [item for item in measures if item]
        tolerance: dict[str, Any] | None = None
        tolerance_id = plus_minus.get(entity.entity_id)
        if tolerance_id and entities.get(tolerance_id):
            tolerance_entity = entities[tolerance_id]
            bounds = [_measure(ref, entities, units, default_unit) for ref in tolerance_entity.references]
            bounds = [item for item in bounds if item]
            tolerance = {
                "step_tolerance_value_entity_id": tolerance_id,
                "lower": bounds[0] if bounds else None,
                "upper": bounds[1] if len(bounds) > 1 else None,
            }
        paths, target_ids, face_ids = _target_paths(target_aspects, outgoing, usages, face_aliases)
        name = _first_string(entity, kind.replace("_", " ").title())
        nominal = measures[-1] if measures else None
        raw_text = name
        if nominal:
            raw_text += f": {nominal['value']:g} {nominal['unit']}"
        if tolerance:
            lower = (tolerance.get("lower") or {}).get("value")
            upper = (tolerance.get("upper") or {}).get("value")
            raw_text += f" ({lower if lower is not None else '?'} / +{upper if upper is not None else '?'})"
        annotations.append(
            {
                "pmi_id": f"PMI-{entity.entity_id}",
                "step_pmi_entity_id": entity.entity_id,
                "ap242_type": kind,
                "category": "dimension",
                "name": name,
                "raw_text": raw_text,
                "values": {"nominal": nominal, "plus_minus_tolerance": tolerance},
                "semantic_target_shape_aspect_ids": sorted(set(target_aspects)),
                "target_step_entity_ids": target_ids,
                "target_face_ids": face_ids,
                "mapping_status": "authoritative_ap242" if face_ids else ("review" if target_ids else "unresolved"),
                "confidence": 1.0 if face_ids else 0.0,
                "provenance": {
                    "method": "AP242 semantic references + OCC entity/Face bridge",
                    "semantic_paths": paths,
                    "inference_or_geometric_matching": False,
                },
            }
        )
    return annotations


def _gdt_annotations(
    entities: dict[int, StepEntity],
    units: dict[int, str],
    default_unit: str,
    outgoing: dict[int, list[tuple[int, int]]],
    usages: dict[int, list[tuple[int, int]]],
    face_aliases: dict[int, list[int]],
    frame_by_id: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    excluded = {"GEOMETRIC_TOLERANCE", "PLUS_MINUS_TOLERANCE", "TOLERANCE_VALUE"}
    modifier_types = {"UNEQUALLY_DISPOSED_GEOMETRIC_TOLERANCE"}
    annotations: list[dict[str, Any]] = []
    for entity in entities.values():
        candidates = [name for name in entity.types if name.endswith("_TOLERANCE") and name not in excluded]
        if not candidates:
            continue
        base_candidates = [name for name in candidates if name not in modifier_types]
        kind = base_candidates[-1] if base_candidates else candidates[-1]
        modifiers = [name for name in candidates if name in modifier_types]
        target_aspects = [ref for ref in entity.references if _shape_aspect(entities.get(ref))]
        measure_ids = [ref for ref in entity.references if _measure(ref, entities, units, default_unit)]
        tolerance = _measure(measure_ids[0], entities, units, default_unit) if measure_ids else None
        datum_system_ids = [ref for ref in entity.references if ref in frame_by_id]
        datum_sequence = (frame_by_id.get(datum_system_ids[0], {}) or {}).get("sequence", []) if datum_system_ids else []
        paths, target_ids, face_ids = _target_paths(target_aspects, outgoing, usages, face_aliases)
        name = _first_string(entity, kind.replace("_", " ").title())
        labels = " | ".join(item["label"] for item in datum_sequence)
        raw_text = f"{kind.removesuffix('_TOLERANCE').replace('_', ' ').title()}"
        if tolerance:
            raw_text += f" {tolerance['value']:g} {tolerance['unit']}"
        if labels:
            raw_text += f" | {labels}"
        annotations.append(
            {
                "pmi_id": f"PMI-{entity.entity_id}",
                "step_pmi_entity_id": entity.entity_id,
                "ap242_type": kind,
                "category": "gdt",
                "name": name,
                "raw_text": raw_text,
                "values": {
                    "geometric_characteristics": [kind.removesuffix("_TOLERANCE").replace("_", " ").title()],
                    "tolerance": tolerance,
                    "tolerances": [f"{tolerance['value']:g} {tolerance['unit']}"] if tolerance else [],
                    "tolerances_mm": [tolerance["value_mm"]] if tolerance and "value_mm" in tolerance else [],
                    "datum_system_ids": datum_system_ids,
                    "datum_references": [item["label"] for item in datum_sequence],
                    "datum_sequence": datum_sequence,
                    "modifiers": modifiers,
                },
                "semantic_target_shape_aspect_ids": sorted(set(target_aspects)),
                "target_step_entity_ids": target_ids,
                "target_face_ids": face_ids,
                "mapping_status": "authoritative_ap242" if face_ids else ("review" if target_ids else "unresolved"),
                "confidence": 1.0 if face_ids else 0.0,
                "provenance": {
                    "method": "AP242 semantic references + OCC entity/Face bridge",
                    "semantic_paths": paths,
                    "inference_or_geometric_matching": False,
                },
            }
        )
    return annotations


def parse_ap242(step_path: Path | str, face_bridge: dict[str, Any]) -> dict[str, Any]:
    source = Path(step_path)
    if source.suffix.lower() not in {".step", ".stp", ".p21"}:
        raise ValueError("仅支持 STEP Part 21 文件（.step/.stp/.p21）")
    if source.stat().st_size > AP242_MAX_FILE_MIB * 1024 * 1024:
        raise ValueError(f"STEP 文件超过 {AP242_MAX_FILE_MIB} MiB 安全上限")
    text = source.read_text(encoding="utf-8", errors="replace")
    entities, duplicate_ids = _scan_entities(text)
    if not entities:
        raise ValueError("未找到 STEP Part 21 实体")
    schema_match = re.search(r"FILE_SCHEMA\s*\(\s*\((.*?)\)\s*\)", text, flags=re.I | re.S)
    schemas = _strings(schema_match.group(1)) if schema_match else []
    is_ap242 = any("AP242" in item.upper() or "MANAGED_MODEL_BASED_3D_ENGINEERING" in item.upper() for item in schemas)
    if not is_ap242:
        raise ValueError(f"输入文件不是可识别的 STEP AP242：{schemas or ['unknown schema']}")

    units, default_unit = _unit_table(entities)
    outgoing, usages = _semantic_graph(entities)
    aliases = _face_aliases(entities, face_bridge)
    datums, frames, frame_by_id = _datum_model(entities, outgoing, usages, aliases)
    annotations = _dimension_annotations(entities, units, default_unit, outgoing, usages, aliases)
    annotations.extend(_gdt_annotations(entities, units, default_unit, outgoing, usages, aliases, frame_by_id))
    annotations.sort(key=lambda item: item["step_pmi_entity_id"])

    known = set(entities)
    dangling = sorted({ref for entity in entities.values() for ref in entity.references if ref not in known})
    products = [entity for entity in entities.values() if "PRODUCT" in entity.types]
    product_strings = _strings(products[0].rhs) if products else []
    material_entities = [entity for entity in entities.values() if "MATERIAL_DESIGNATION" in entity.types]
    material = _first_string(material_entities[0]) if material_entities else ""
    mapped = sum(bool(item["target_face_ids"]) for item in annotations)
    semantic_types = [name for entity in entities.values() for name in entity.types]
    validation = {
        "part21_parse_status": "valid" if not duplicate_ids else "invalid",
        "file_schema": schemas,
        "ap242_confirmed": is_ap242,
        "semantic_pmi_present": bool(annotations or datums),
        "graphic_pmi_present": "TESSELLATED_CURVE_SET" in semantic_types or "DRAUGHTING_MODEL" in semantic_types,
        "duplicate_entity_ids": duplicate_ids,
        "dangling_reference_count": len(dangling),
        "dangling_references": dangling[:100],
        "native_conformance": "not_claimed; run NIST STEP File Analyzer and CAx-IF validation before release",
        "face_bridge": face_bridge,
    }
    return {
        "schema": "BIT-AP242-MBD/2.0",
        "source": {
            "filename": source.name,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "file_schema": schemas,
        },
        "product": {
            "part_name": product_strings[1] if len(product_strings) > 1 else (product_strings[0] if product_strings else source.stem),
            "material": material,
            "primary_length_unit": default_unit,
        },
        "validation": validation,
        "datum_definitions": datums,
        "datum_reference_frames": frames,
        "pmi_annotations": annotations,
        "statistics": {
            "step_entity_count": len(entities),
            "face_count": int(face_bridge.get("face_count", 0)),
            "dimension_count": sum(item["category"] == "dimension" for item in annotations),
            "gdt_count": sum(item["category"] == "gdt" for item in annotations),
            "pmi_count": len(annotations),
            "datum_count": len(datums),
            "datum_reference_frame_count": len(frames),
            "authoritative_face_mapping_count": mapped,
            "semantic_face_mapping_coverage": round(mapped / max(len(annotations), 1), 6),
        },
        "research_semantics": {
            "authoritative_source": "STEP AP242 semantic PMI",
            "association_method": "Part21 semantic reference graph joined through OCC transfer labels",
            "traceability_chain": "PMI -> ShapeAspect -> GeometricItemSpecificUsage -> STEP entity -> OCC/AAGNet Face",
            "probabilistic_pmi_geometry_matching": False,
        },
    }
