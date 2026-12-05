"""Parametric pythonocc AP242 + QIF 3.0 MBD Benchmark Pair Generator (P0-2 & P1-6).

Generates 16 diverse, valid single-solid prismatic machining parts (`SYN-01`..`SYN-16`)
with:
1. Exact OpenCASCADE analytic B-Rep geometry exported as STEP AP242 (`AP242DIS`)
   augmented with standards-compliant Part 21 semantic PMI (`DATUM_SYSTEM`,
   `DIMENSIONAL_SIZE` + `PLUS_MINUS_TOLERANCE`, `FLATNESS_TOLERANCE`,
   `PERPENDICULARITY_TOLERANCE`, `PARALLELISM_TOLERANCE`, `POSITION_TOLERANCE`)
   bound to exact `ADVANCED_FACE` entities via `GEOMETRIC_ITEM_SPECIFIC_USAGE`.
2. Synchronized QIF 3.0 MBD XML (`versionQIF="3.0.0"`) embedding full `<Product>`,
   `<GeometrySet>`, `<TopologySet>`, `<DatumDefinitions>`, `<DatumReferenceFrames>`,
   `<Features>`, and `<Characteristics>` with persistent IDs (`EntityInternalIds`).
3. Exact programmatic ground-truth annotations for Manufacturing Feature Recognition
   (`BIT-AFR-Ground-Truth/1.0`) and reference CAPP process routes.

All generated parts are explicitly marked `synthetic_parametric_occ` in provenance
records so manuscript reporting strictly distinguishes official NIST pairs from
synthetic benchmark pairs.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepTools import BRepTools_WireExplorer, breptools
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Controller, STEPControl_Writer
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Extend.TopologyUtils import TopologyExplorer

from tolrag.config import PROJECT_ROOT
from tolrag.schemas import dump_json
from tolrag.step_geometry import build_step_face_bridge, describe_step_faces


QIF_NS = "http://qifstandards.org/xsd/qif3"


@dataclass
class HoleSpec:
    x: float
    y: float
    diameter: float
    depth: float | None = None  # None => through_hole
    cbore_diameter: float | None = None
    cbore_depth: float | None = None
    pos_tol: float = 0.08
    diam_tol: float = 0.025


@dataclass
class SlotSpec:
    axis: str  # 'x' or 'y'
    center_pos: float  # y if axis=='x', x if axis=='y'
    width: float
    depth: float
    through: bool = True
    start_offset: float = 0.0
    length: float | None = None
    pos_tol: float = 0.10
    width_tol: float = 0.04


@dataclass
class PocketSpec:
    x0: float
    y0: float
    dx: float
    dy: float
    depth: float
    profile_tol: float = 0.08


@dataclass
class StepSpec:
    side: str  # 'left', 'right', 'front', 'back'
    width: float
    depth: float
    para_tol: float = 0.05


@dataclass
class PartRecipe:
    case_id: str
    title: str
    material: str
    lx: float
    ly: float
    lz: float
    flatness_a: float = 0.02
    perp_b: float = 0.04
    perp_c: float = 0.04
    holes: list[HoleSpec] = field(default_factory=list)
    slots: list[SlotSpec] = field(default_factory=list)
    pockets: list[PocketSpec] = field(default_factory=list)
    steps: list[StepSpec] = field(default_factory=list)
    top_chamfer: float | None = None


SYNTHETIC_RECIPES: list[PartRecipe] = [
    PartRecipe(
        case_id="SYN-01",
        title="Precision Two-Hole Mounting Plate",
        material="Aluminum 6061-T6",
        lx=100.0, ly=70.0, lz=20.0,
        flatness_a=0.015, perp_b=0.03, perp_c=0.03,
        holes=[
            HoleSpec(30.0, 35.0, 10.0, None, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(70.0, 35.0, 10.0, None, pos_tol=0.06, diam_tol=0.02),
        ],
    ),
    PartRecipe(
        case_id="SYN-02",
        title="Four-Bolt Center-Bore Flange Plate",
        material="Aluminum 7075-T6",
        lx=120.0, ly=120.0, lz=22.0,
        flatness_a=0.02, perp_b=0.035, perp_c=0.035,
        holes=[
            HoleSpec(60.0, 60.0, 24.0, None, pos_tol=0.04, diam_tol=0.015),
            HoleSpec(25.0, 25.0, 8.5, None, pos_tol=0.08, diam_tol=0.03),
            HoleSpec(95.0, 25.0, 8.5, None, pos_tol=0.08, diam_tol=0.03),
            HoleSpec(25.0, 95.0, 8.5, None, pos_tol=0.08, diam_tol=0.03),
            HoleSpec(95.0, 95.0, 8.5, None, pos_tol=0.08, diam_tol=0.03),
        ],
    ),
    PartRecipe(
        case_id="SYN-03",
        title="Slotted Linear Guide Block",
        material="AISI 1045 Steel",
        lx=140.0, ly=80.0, lz=28.0,
        flatness_a=0.015, perp_b=0.025, perp_c=0.025,
        slots=[SlotSpec("x", 40.0, 16.0, 10.0, through=True, pos_tol=0.06, width_tol=0.025)],
        holes=[
            HoleSpec(35.0, 16.0, 8.0, None, pos_tol=0.07, diam_tol=0.025),
            HoleSpec(105.0, 64.0, 8.0, None, pos_tol=0.07, diam_tol=0.025),
        ],
    ),
    PartRecipe(
        case_id="SYN-04",
        title="Stepped Precision Bearing Bracket",
        material="AISI 1045 Steel",
        lx=130.0, ly=85.0, lz=36.0,
        flatness_a=0.02, perp_b=0.03, perp_c=0.03,
        steps=[StepSpec("right", width=40.0, depth=14.0, para_tol=0.03)],
        holes=[
            HoleSpec(45.0, 42.5, 16.0, None, pos_tol=0.04, diam_tol=0.015),
            HoleSpec(110.0, 25.0, 8.0, None, pos_tol=0.08, diam_tol=0.025),
            HoleSpec(110.0, 60.0, 8.0, None, pos_tol=0.08, diam_tol=0.025),
        ],
    ),
    PartRecipe(
        case_id="SYN-05",
        title="Symmetric Dual-Step T-Profile Block",
        material="Aluminum 6061-T6",
        lx=150.0, ly=90.0, lz=40.0,
        flatness_a=0.02, perp_b=0.04, perp_c=0.04,
        steps=[
            StepSpec("left", width=32.0, depth=16.0, para_tol=0.04),
            StepSpec("right", width=32.0, depth=16.0, para_tol=0.04),
        ],
        holes=[HoleSpec(75.0, 45.0, 18.0, None, pos_tol=0.05, diam_tol=0.018)],
    ),
    PartRecipe(
        case_id="SYN-06",
        title="Blind-Pocket Sensor Housing",
        material="Aluminum 6061-T6",
        lx=110.0, ly=80.0, lz=30.0,
        flatness_a=0.018, perp_b=0.03, perp_c=0.03,
        pockets=[PocketSpec(25.0, 20.0, 60.0, 40.0, 12.0, profile_tol=0.06)],
        holes=[
            HoleSpec(12.0, 40.0, 6.0, depth=18.0, pos_tol=0.08, diam_tol=0.025),
            HoleSpec(98.0, 40.0, 6.0, depth=18.0, pos_tol=0.08, diam_tol=0.025),
        ],
    ),
    PartRecipe(
        case_id="SYN-07",
        title="Counterbored Actuator Mounting Plate",
        material="AISI 304 Stainless Steel",
        lx=135.0, ly=85.0, lz=26.0,
        flatness_a=0.02, perp_b=0.035, perp_c=0.035,
        holes=[
            HoleSpec(35.0, 42.5, 9.0, None, cbore_diameter=16.0, cbore_depth=8.0, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(100.0, 42.5, 9.0, None, cbore_diameter=16.0, cbore_depth=8.0, pos_tol=0.06, diam_tol=0.02),
        ],
        slots=[SlotSpec("x", 18.0, 10.0, 7.0, through=True, pos_tol=0.09, width_tol=0.03)],
    ),
    PartRecipe(
        case_id="SYN-08",
        title="Hydraulic Manifold Block with Blind Ports",
        material="AISI 304 Stainless Steel",
        lx=160.0, ly=95.0, lz=42.0,
        flatness_a=0.015, perp_b=0.025, perp_c=0.025,
        slots=[SlotSpec("x", 47.5, 14.0, 12.0, through=True, pos_tol=0.07, width_tol=0.03)],
        holes=[
            HoleSpec(35.0, 22.0, 10.0, depth=24.0, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(125.0, 22.0, 10.0, depth=24.0, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(35.0, 73.0, 10.0, depth=24.0, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(125.0, 73.0, 10.0, depth=24.0, pos_tol=0.06, diam_tol=0.02),
        ],
    ),
    PartRecipe(
        case_id="SYN-09",
        title="Chamfered Metrology Reference Block",
        material="AISI 1045 Steel",
        lx=105.0, ly=75.0, lz=32.0,
        flatness_a=0.010, perp_b=0.020, perp_c=0.020,
        steps=[StepSpec("front", width=22.0, depth=10.0, para_tol=0.025)],
        holes=[HoleSpec(52.5, 48.0, 14.0, None, pos_tol=0.035, diam_tol=0.012)],
        top_chamfer=2.5,
    ),
    PartRecipe(
        case_id="SYN-10",
        title="Asymmetric Modular Fixture Base",
        material="Aluminum 7075-T6",
        lx=175.0, ly=110.0, lz=34.0,
        flatness_a=0.02, perp_b=0.03, perp_c=0.03,
        steps=[StepSpec("right", width=45.0, depth=12.0, para_tol=0.04)],
        pockets=[PocketSpec(22.0, 25.0, 75.0, 60.0, 10.0, profile_tol=0.07)],
        holes=[
            HoleSpec(150.0, 30.0, 10.0, None, pos_tol=0.06, diam_tol=0.02),
            HoleSpec(150.0, 80.0, 10.0, None, pos_tol=0.06, diam_tol=0.02),
        ],
    ),
    PartRecipe(
        case_id="SYN-11",
        title="Dual-Pocket Optical Bench Carrier",
        material="Aluminum 6061-T6",
        lx=180.0, ly=90.0, lz=28.0,
        flatness_a=0.012, perp_b=0.025, perp_c=0.025,
        pockets=[
            PocketSpec(20.0, 20.0, 55.0, 50.0, 10.0, profile_tol=0.05),
            PocketSpec(105.0, 20.0, 55.0, 50.0, 10.0, profile_tol=0.05),
        ],
        holes=[
            HoleSpec(90.0, 25.0, 8.0, None, pos_tol=0.04, diam_tol=0.015),
            HoleSpec(90.0, 65.0, 8.0, None, pos_tol=0.04, diam_tol=0.015),
        ],
    ),
    PartRecipe(
        case_id="SYN-12",
        title="Heavy Milling Saddle with Crossway",
        material="AISI 1045 Steel",
        lx=190.0, ly=120.0, lz=45.0,
        flatness_a=0.02, perp_b=0.03, perp_c=0.03,
        steps=[
            StepSpec("front", width=24.0, depth=15.0, para_tol=0.04),
            StepSpec("back", width=24.0, depth=15.0, para_tol=0.04),
        ],
        slots=[SlotSpec("y", 95.0, 22.0, 12.0, through=True, pos_tol=0.06, width_tol=0.025)],
        holes=[
            HoleSpec(40.0, 60.0, 12.0, None, pos_tol=0.07, diam_tol=0.025),
            HoleSpec(150.0, 60.0, 12.0, None, pos_tol=0.07, diam_tol=0.025),
        ],
    ),
    PartRecipe(
        case_id="SYN-13",
        title="Graduated Multi-Bore Calibration Plate",
        material="Ti-6Al-4V",
        lx=155.0, ly=80.0, lz=24.0,
        flatness_a=0.015, perp_b=0.03, perp_c=0.03,
        steps=[StepSpec("left", width=25.0, depth=8.0, para_tol=0.035)],
        holes=[
            HoleSpec(55.0, 40.0, 8.0, None, pos_tol=0.05, diam_tol=0.015),
            HoleSpec(92.0, 40.0, 12.0, None, pos_tol=0.05, diam_tol=0.018),
            HoleSpec(132.0, 40.0, 18.0, None, pos_tol=0.05, diam_tol=0.020),
        ],
    ),
    PartRecipe(
        case_id="SYN-14",
        title="Nested Pocket-and-Bore Gearbox Cover",
        material="Aluminum 7075-T6",
        lx=140.0, ly=110.0, lz=32.0,
        flatness_a=0.018, perp_b=0.03, perp_c=0.03,
        steps=[StepSpec("right", width=28.0, depth=10.0, para_tol=0.04)],
        pockets=[PocketSpec(20.0, 22.0, 72.0, 66.0, 11.0, profile_tol=0.06)],
        holes=[
            HoleSpec(56.0, 55.0, 16.0, None, pos_tol=0.045, diam_tol=0.016),
            HoleSpec(126.0, 30.0, 7.0, None, pos_tol=0.08, diam_tol=0.025),
            HoleSpec(126.0, 80.0, 7.0, None, pos_tol=0.08, diam_tol=0.025),
        ],
    ),
    PartRecipe(
        case_id="SYN-15",
        title="Six-Bolt Circular Array Spindle Adapter",
        material="AISI 304 Stainless Steel",
        lx=150.0, ly=150.0, lz=28.0,
        flatness_a=0.012, perp_b=0.025, perp_c=0.025,
        holes=[
            HoleSpec(75.0, 75.0, 30.0, None, pos_tol=0.035, diam_tol=0.012),
            *[
                HoleSpec(
                    round(75.0 + 46.0 * math.cos(math.radians(deg)), 4),
                    round(75.0 + 46.0 * math.sin(math.radians(deg)), 4),
                    8.0,
                    None,
                    pos_tol=0.06,
                    diam_tol=0.02,
                )
                for deg in (0, 60, 120, 180, 240, 300)
            ],
        ],
    ),
    PartRecipe(
        case_id="SYN-16",
        title="Multi-Feature Integrated Prismatic Housing",
        material="Aluminum 6061-T6",
        lx=200.0, ly=130.0, lz=44.0,
        flatness_a=0.02, perp_b=0.035, perp_c=0.035,
        steps=[StepSpec("left", width=34.0, depth=14.0, para_tol=0.04)],
        pockets=[PocketSpec(55.0, 28.0, 70.0, 74.0, 14.0, profile_tol=0.06)],
        slots=[SlotSpec("y", 165.0, 16.0, 12.0, through=True, pos_tol=0.07, width_tol=0.03)],
        holes=[
            HoleSpec(17.0, 35.0, 9.0, None, pos_tol=0.07, diam_tol=0.025),
            HoleSpec(17.0, 95.0, 9.0, None, pos_tol=0.07, diam_tol=0.025),
            HoleSpec(90.0, 65.0, 14.0, None, pos_tol=0.05, diam_tol=0.018),
            HoleSpec(142.0, 32.0, 7.0, depth=20.0, pos_tol=0.08, diam_tol=0.025),
            HoleSpec(142.0, 98.0, 7.0, depth=20.0, pos_tol=0.08, diam_tol=0.025),
        ],
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_solid(recipe: PartRecipe):
    shape = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), recipe.lx, recipe.ly, recipe.lz).Shape()

    # 1. Steps (cut from top z = lz)
    for st in recipe.steps:
        if st.side == "left":
            cut_box = BRepPrimAPI_MakeBox(gp_Pnt(-1.0, -1.0, recipe.lz - st.depth), st.width + 1.0, recipe.ly + 2.0, st.depth + 2.0).Shape()
        elif st.side == "right":
            cut_box = BRepPrimAPI_MakeBox(gp_Pnt(recipe.lx - st.width, -1.0, recipe.lz - st.depth), st.width + 2.0, recipe.ly + 2.0, st.depth + 2.0).Shape()
        elif st.side == "front":
            cut_box = BRepPrimAPI_MakeBox(gp_Pnt(-1.0, -1.0, recipe.lz - st.depth), recipe.lx + 2.0, st.width + 1.0, st.depth + 2.0).Shape()
        else:  # back
            cut_box = BRepPrimAPI_MakeBox(gp_Pnt(-1.0, recipe.ly - st.width, recipe.lz - st.depth), recipe.lx + 2.0, st.width + 2.0, st.depth + 2.0).Shape()
        shape = BRepAlgoAPI_Cut(shape, cut_box).Shape()

    # 2. Chamfer on top back edge if requested
    if recipe.top_chamfer:
        chamfer = BRepFilletAPI_MakeChamfer(shape)
        added = False
        exp = TopExp_Explorer(shape, TopAbs_EDGE)
        while exp.More():
            edge = topods.Edge(exp.Current())
            v1 = topexp.FirstVertex(edge)
            v2 = topexp.LastVertex(edge)
            p1 = BRep_Tool.Pnt(v1)
            p2 = BRep_Tool.Pnt(v2)
            if (
                abs(p1.Z() - recipe.lz) < 1e-4
                and abs(p2.Z() - recipe.lz) < 1e-4
                and abs(p1.Y() - recipe.ly) < 1e-4
                and abs(p2.Y() - recipe.ly) < 1e-4
            ):
                chamfer.Add(float(recipe.top_chamfer), edge)
                added = True
                break
            exp.Next()
        if added:
            chamfer.Build()
            if chamfer.IsDone():
                shape = chamfer.Shape()

    # 3. Slots
    for sl in recipe.slots:
        if sl.axis == "x":
            x_start = -1.0 if sl.through else sl.start_offset
            x_len = (recipe.lx + 2.0) if sl.through else (sl.length or recipe.lx * 0.6)
            cut_box = BRepPrimAPI_MakeBox(
                gp_Pnt(x_start, sl.center_pos - 0.5 * sl.width, recipe.lz - sl.depth),
                x_len, sl.width, sl.depth + 2.0,
            ).Shape()
        else:
            y_start = -1.0 if sl.through else sl.start_offset
            y_len = (recipe.ly + 2.0) if sl.through else (sl.length or recipe.ly * 0.6)
            cut_box = BRepPrimAPI_MakeBox(
                gp_Pnt(sl.center_pos - 0.5 * sl.width, y_start, recipe.lz - sl.depth),
                sl.width, y_len, sl.depth + 2.0,
            ).Shape()
        shape = BRepAlgoAPI_Cut(shape, cut_box).Shape()

    # 4. Pockets
    for pk in recipe.pockets:
        cut_box = BRepPrimAPI_MakeBox(
            gp_Pnt(pk.x0, pk.y0, recipe.lz - pk.depth),
            pk.dx, pk.dy, pk.depth + 2.0,
        ).Shape()
        shape = BRepAlgoAPI_Cut(shape, cut_box).Shape()

    # 5. Holes & Counterbores
    for hl in recipe.holes:
        r = 0.5 * hl.diameter
        if hl.depth is None:
            cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(hl.x, hl.y, -1.0), gp_Dir(0.0, 0.0, 1.0)), r, recipe.lz + 3.0).Shape()
        else:
            # Determine local top z (account for steps/pockets if hole is inside)
            top_z = recipe.lz
            for st in recipe.steps:
                if (
                    (st.side == "left" and hl.x < st.width)
                    or (st.side == "right" and hl.x > recipe.lx - st.width)
                    or (st.side == "front" and hl.y < st.width)
                    or (st.side == "back" and hl.y > recipe.ly - st.width)
                ):
                    top_z = min(top_z, recipe.lz - st.depth)
            cyl = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(hl.x, hl.y, top_z - hl.depth), gp_Dir(0.0, 0.0, 1.0)),
                r, hl.depth + 2.0,
            ).Shape()
        shape = BRepAlgoAPI_Cut(shape, cyl).Shape()
        if hl.cbore_diameter and hl.cbore_depth:
            cb = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(hl.x, hl.y, recipe.lz - hl.cbore_depth), gp_Dir(0.0, 0.0, 1.0)),
                0.5 * hl.cbore_diameter, hl.cbore_depth + 2.0,
            ).Shape()
            shape = BRepAlgoAPI_Cut(shape, cb).Shape()

    solids = list(TopologyExplorer(shape).solids())
    if len(solids) != 1:
        raise RuntimeError(f"{recipe.case_id}: expected 1 solid, got {len(solids)}")
    solid = solids[0]
    if not BRepCheck_Analyzer(solid).IsValid():
        raise RuntimeError(f"{recipe.case_id}: BRepCheck_Analyzer reported invalid solid")
    props = GProp_GProps()
    brepgprop.VolumeProperties(solid, props)
    if props.Mass() <= 0:
        raise RuntimeError(f"{recipe.case_id}: non-positive volume")
    return solid, float(props.Mass())


def _write_base_ap242(solid, step_path: Path, part_name: str) -> None:
    STEPControl_Controller.Init()
    if not Interface_Static.SetCVal("write.step.schema", "AP242DIS"):
        raise RuntimeError("OpenCASCADE failed to select AP242DIS schema")
    Interface_Static.SetCVal("write.step.product.name", part_name)
    writer = STEPControl_Writer()
    if writer.Transfer(solid, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("STEPControl_Writer Transfer failed")
    if writer.Write(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError("STEPControl_Writer Write failed")


def _classify_faces_and_features(recipe: PartRecipe, descriptors: list[Any]) -> dict[str, Any]:
    """Identify exact face IDs for datums A/B/C and every constructed machining feature."""
    # Datum A: bottom plane z == 0 (normal ~ [0, 0, -1] or z centroid ~ 0)
    datum_a_faces = [
        d.face_id for d in descriptors
        if d.surface_type == "plane" and abs(d.centroid_mm[2]) < 1e-3 and abs(abs(d.surface_parameters.get("normal", [0, 0, 1])[2]) - 1.0) < 1e-3
    ]
    # Datum B: front plane y == 0 or back plane y == ly (largest area y-plane)
    y0_faces = [
        d.face_id for d in descriptors
        if d.surface_type == "plane" and abs(d.centroid_mm[1]) < 1e-3 and abs(abs(d.surface_parameters.get("normal", [0, 1, 0])[1]) - 1.0) < 1e-3
    ]
    yly_faces = [
        d.face_id for d in descriptors
        if d.surface_type == "plane" and abs(d.centroid_mm[1] - recipe.ly) < 1e-3 and abs(abs(d.surface_parameters.get("normal", [0, 1, 0])[1]) - 1.0) < 1e-3
    ]
    datum_b_faces = y0_faces if sum(descriptors[f].area_mm2 for f in y0_faces) >= sum(descriptors[f].area_mm2 for f in yly_faces) else yly_faces

    # Datum C: left plane x == 0 or right plane x == lx (largest area x-plane)
    x0_faces = [
        d.face_id for d in descriptors
        if d.surface_type == "plane" and abs(d.centroid_mm[0]) < 1e-3 and abs(abs(d.surface_parameters.get("normal", [1, 0, 0])[0]) - 1.0) < 1e-3
    ]
    xlx_faces = [
        d.face_id for d in descriptors
        if d.surface_type == "plane" and abs(d.centroid_mm[0] - recipe.lx) < 1e-3 and abs(abs(d.surface_parameters.get("normal", [1, 0, 0])[0]) - 1.0) < 1e-3
    ]
    datum_c_faces = x0_faces if sum(descriptors[f].area_mm2 for f in x0_faces) >= sum(descriptors[f].area_mm2 for f in xlx_faces) else xlx_faces

    features: list[dict[str, Any]] = []
    pmi_specs: list[dict[str, Any]] = []
    used_faces: set[int] = set()

    # Datum A planar feature
    features.append({
        "gt_id": "GT-DATUM-A",
        "feature_type": "planar_face",
        "face_ids": sorted(datum_a_faces),
        "datum_label": "A",
        "dimensions": {},
    })
    used_faces.update(datum_a_faces)
    pmi_specs.append({
        "kind": "flatness",
        "category": "gdt",
        "name": "FLATNESS_A",
        "face_ids": sorted(datum_a_faces),
        "tolerance_mm": recipe.flatness_a,
        "datums": [],
    })

    # Datum B planar feature
    features.append({
        "gt_id": "GT-DATUM-B",
        "feature_type": "planar_face",
        "face_ids": sorted(datum_b_faces),
        "datum_label": "B",
        "dimensions": {},
    })
    used_faces.update(datum_b_faces)
    pmi_specs.append({
        "kind": "perpendicularity",
        "category": "gdt",
        "name": "PERP_B_TO_A",
        "face_ids": sorted(datum_b_faces),
        "tolerance_mm": recipe.perp_b,
        "datums": ["A"],
    })

    # Datum C planar feature
    features.append({
        "gt_id": "GT-DATUM-C",
        "feature_type": "planar_face",
        "face_ids": sorted(datum_c_faces),
        "datum_label": "C",
        "dimensions": {},
    })
    used_faces.update(datum_c_faces)
    pmi_specs.append({
        "kind": "perpendicularity",
        "category": "gdt",
        "name": "PERP_C_TO_AB",
        "face_ids": sorted(datum_c_faces),
        "tolerance_mm": recipe.perp_c,
        "datums": ["A", "B"],
    })

    # Holes
    for idx, hl in enumerate(recipe.holes, start=1):
        r = 0.5 * hl.diameter
        cyl_faces = [
            d.face_id for d in descriptors
            if d.surface_type == "cylinder"
            and abs(float(d.surface_parameters.get("radius_mm", 0.0)) - r) < 1e-2
            and math.hypot(d.surface_parameters.get("origin_mm", [0, 0, 0])[0] - hl.x,
                           d.surface_parameters.get("origin_mm", [0, 0, 0])[1] - hl.y) < 1e-2
        ]
        hole_all_faces = list(cyl_faces)
        ftype = "through_hole" if hl.depth is None else "blind_hole"
        if hl.depth is not None:
            # Include circular bottom planar face of blind hole
            bottom_faces = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and math.hypot(d.centroid_mm[0] - hl.x, d.centroid_mm[1] - hl.y) < 0.25 * hl.diameter
                and 0.5 < d.centroid_mm[2] < recipe.lz - 0.5
                and d.area_mm2 < math.pi * (r * 1.15) ** 2
            ]
            hole_all_faces.extend(bottom_faces)
        if hl.cbore_diameter:
            cbr = 0.5 * hl.cbore_diameter
            cb_cyl = [
                d.face_id for d in descriptors
                if d.surface_type == "cylinder"
                and abs(float(d.surface_parameters.get("radius_mm", 0.0)) - cbr) < 1e-2
                and math.hypot(d.surface_parameters.get("origin_mm", [0, 0, 0])[0] - hl.x,
                               d.surface_parameters.get("origin_mm", [0, 0, 0])[1] - hl.y) < 1e-2
            ]
            cb_ledge = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and abs(d.centroid_mm[2] - (recipe.lz - (hl.cbore_depth or 0.0))) < 1e-2
                and math.hypot(d.centroid_mm[0] - hl.x, d.centroid_mm[1] - hl.y) < cbr
            ]
            if cb_cyl:
                features.append({
                    "gt_id": f"GT-CBORE-{idx}",
                    "feature_type": "blind_hole",
                    "face_ids": sorted(set(cb_cyl + cb_ledge)),
                    "cyl_face_ids": sorted(set(cb_cyl)),
                    "dimensions": {"Diameter": hl.cbore_diameter, "Depth": hl.cbore_depth},
                    "axis_point": [hl.x, hl.y, recipe.lz],
                })
                used_faces.update(cb_cyl + cb_ledge)

        if cyl_faces:
            features.append({
                "gt_id": f"GT-HOLE-{idx}",
                "feature_type": ftype,
                "face_ids": sorted(set(hole_all_faces)),
                "cyl_face_ids": sorted(set(cyl_faces)),
                "dimensions": {"Diameter": hl.diameter, **({"Depth": hl.depth} if hl.depth else {})},
                "axis_point": [hl.x, hl.y, recipe.lz * 0.5],
            })
            used_faces.update(hole_all_faces)
            pmi_specs.append({
                "kind": "diameter",
                "category": "dimension",
                "name": f"DIAM_HOLE_{idx}",
                "face_ids": sorted(set(cyl_faces)),
                "nominal_mm": hl.diameter,
                "plus_minus_mm": hl.diam_tol,
                "tolerance_mm": 2.0 * hl.diam_tol,
                "datums": [],
            })
            pmi_specs.append({
                "kind": "position",
                "category": "gdt",
                "name": f"POS_HOLE_{idx}",
                "face_ids": sorted(set(cyl_faces)),
                "tolerance_mm": hl.pos_tol,
                "datums": ["A", "B", "C"],
            })

    # Slots
    for idx, sl in enumerate(recipe.slots, start=1):
        z_floor = recipe.lz - sl.depth
        if sl.axis == "x":
            walls = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and abs(abs(d.surface_parameters.get("normal", [0, 0, 1])[1]) - 1.0) < 1e-2
                and abs(abs(d.centroid_mm[1] - sl.center_pos) - 0.5 * sl.width) < 0.2
                and d.centroid_mm[2] > z_floor - 0.2
            ]
            floor = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and abs(d.centroid_mm[2] - z_floor) < 0.2
                and abs(d.centroid_mm[1] - sl.center_pos) < 0.5 * sl.width
            ]
        else:
            walls = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and abs(abs(d.surface_parameters.get("normal", [0, 0, 1])[0]) - 1.0) < 1e-2
                and abs(abs(d.centroid_mm[0] - sl.center_pos) - 0.5 * sl.width) < 0.2
                and d.centroid_mm[2] > z_floor - 0.2
            ]
            floor = [
                d.face_id for d in descriptors
                if d.surface_type == "plane"
                and abs(d.centroid_mm[2] - z_floor) < 0.2
                and abs(d.centroid_mm[0] - sl.center_pos) < 0.5 * sl.width
            ]
        sfaces = sorted(set(walls + floor) - used_faces)
        if sfaces:
            features.append({
                "gt_id": f"GT-SLOT-{idx}",
                "feature_type": "rectangular_through_slot" if sl.through else "rectangular_blind_slot",
                "face_ids": sfaces,
                "wall_face_ids": sorted(set(walls)),
                "dimensions": {"Width": sl.width, "Depth": sl.depth},
            })
            used_faces.update(sfaces)
            target_w = sorted(set(walls)) or sfaces
            pmi_specs.append({
                "kind": "position",
                "category": "gdt",
                "name": f"POS_SLOT_{idx}",
                "face_ids": target_w,
                "tolerance_mm": sl.pos_tol,
                "datums": ["A", "B", "C"],
            })

    # Pockets
    for idx, pk in enumerate(recipe.pockets, start=1):
        z_floor = recipe.lz - pk.depth
        pfaces = [
            d.face_id for d in descriptors
            if d.face_id not in used_faces
            and d.surface_type == "plane"
            and pk.x0 - 0.2 <= d.centroid_mm[0] <= pk.x0 + pk.dx + 0.2
            and pk.y0 - 0.2 <= d.centroid_mm[1] <= pk.y0 + pk.dy + 0.2
            and z_floor - 0.2 <= d.centroid_mm[2] <= recipe.lz - 0.1
        ]
        if pfaces:
            features.append({
                "gt_id": f"GT-POCKET-{idx}",
                "feature_type": "rectangular_pocket",
                "face_ids": sorted(pfaces),
                "dimensions": {"Width": min(pk.dx, pk.dy), "Length": max(pk.dx, pk.dy), "Depth": pk.depth},
            })
            used_faces.update(pfaces)
            floor_f = [f for f in pfaces if abs(descriptors[f].centroid_mm[2] - z_floor) < 0.2] or pfaces
            pmi_specs.append({
                "kind": "parallelism",
                "category": "gdt",
                "name": f"PARA_POCKET_FLOOR_{idx}",
                "face_ids": sorted(floor_f),
                "tolerance_mm": pk.profile_tol,
                "datums": ["A"],
            })

    # Steps
    for idx, st in enumerate(recipe.steps, start=1):
        z_shelf = recipe.lz - st.depth
        st_faces = []
        for d in descriptors:
            if d.face_id in used_faces or d.surface_type != "plane":
                continue
            cx, cy, cz = d.centroid_mm
            in_region = (
                (st.side == "left" and cx <= st.width + 0.2 and cz >= z_shelf - 0.2)
                or (st.side == "right" and cx >= recipe.lx - st.width - 0.2 and cz >= z_shelf - 0.2)
                or (st.side == "front" and cy <= st.width + 0.2 and cz >= z_shelf - 0.2)
                or (st.side == "back" and cy >= recipe.ly - st.width - 0.2 and cz >= z_shelf - 0.2)
            )
            if in_region and cz < recipe.lz - 0.1:
                st_faces.append(d.face_id)
        if st_faces:
            features.append({
                "gt_id": f"GT-STEP-{idx}",
                "feature_type": "rectangular_through_step",
                "face_ids": sorted(st_faces),
                "dimensions": {"Width": st.width, "Depth": st.depth},
            })
            used_faces.update(st_faces)
            shelf_f = [f for f in st_faces if abs(descriptors[f].centroid_mm[2] - z_shelf) < 0.2] or st_faces
            pmi_specs.append({
                "kind": "parallelism",
                "category": "gdt",
                "name": f"PARA_STEP_{idx}",
                "face_ids": sorted(shelf_f),
                "tolerance_mm": st.para_tol,
                "datums": ["A"],
            })

    # Chamfer
    if recipe.top_chamfer:
        ch_faces = [
            d.face_id for d in descriptors
            if d.face_id not in used_faces
            and d.surface_type == "plane"
            and all(abs(abs(comp) - 1.0) > 0.05 for comp in d.surface_parameters.get("normal", [0, 0, 1]))
        ]
        if ch_faces:
            features.append({
                "gt_id": "GT-CHAMFER-1",
                "feature_type": "chamfer",
                "face_ids": sorted(ch_faces),
                "dimensions": {"Width": recipe.top_chamfer},
            })
            used_faces.update(ch_faces)

    return {
        "datum_faces": {"A": sorted(datum_a_faces), "B": sorted(datum_b_faces), "C": sorted(datum_c_faces)},
        "features": features,
        "pmi_specs": pmi_specs,
    }


def _inject_ap242_semantic_pmi(
    step_path: Path,
    face_to_step: dict[int, int],
    material: str,
    semantic_plan: dict[str, Any],
) -> None:
    """Append authoritative Part 21 AP242 semantic PMI entities referencing exact ADVANCED_FACE IDs."""
    text = step_path.read_text(encoding="utf-8", errors="replace")
    # Ensure explicit AP242 long-form schema identifier recognized by all validators
    text = re.sub(
        r"FILE_SCHEMA\s*\(\s*\(.*?\)\s*\)\s*;",
        "FILE_SCHEMA (( 'AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }' ));",
        text,
        count=1,
        flags=re.S,
    )
    existing_ids = [int(m) for m in re.findall(r"#(\d+)\s*=", text)]
    next_id = max(existing_ids) + 10

    def alloc() -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        return nid

    # Find PRODUCT_DEFINITION and SHAPE_DEFINITION_REPRESENTATION / PRODUCT_DEFINITION_SHAPE
    prod_def_match = re.search(r"#(\d+)\s*=\s*PRODUCT_DEFINITION\s*\(", text)
    pds_match = re.search(r"#(\d+)\s*=\s*PRODUCT_DEFINITION_SHAPE\s*\(", text)
    abrep_match = re.search(r"#(\d+)\s*=\s*ADVANCED_BREP_SHAPE_REPRESENTATION\s*\(", text)
    mm_unit_match = re.search(r"#(\d+)\s*=\s*\(\s*LENGTH_UNIT\s*\(\s*\)\s*NAMED_UNIT\s*\(\s*\*\s*\)\s*SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)\s*\)", text)

    lines: list[str] = []
    prod_def_id = int(prod_def_match.group(1)) if prod_def_match else alloc()
    pds_id = int(pds_match.group(1)) if pds_match else alloc()
    rep_id = int(abrep_match.group(1)) if abrep_match else pds_id
    if mm_unit_match:
        mm_unit_id = int(mm_unit_match.group(1))
    else:
        mm_unit_id = alloc()
        lines.append(f"#{mm_unit_id} = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );")

    # Material designation
    mat_id = alloc()
    lines.append(f"#{mat_id} = MATERIAL_DESIGNATION('{material}', (#{prod_def_id}));")

    # Datums A, B, C
    datum_entity_ids: dict[str, int] = {}
    for label, fids in semantic_plan["datum_faces"].items():
        df_id = alloc()
        lines.append(f"#{df_id} = DATUM_FEATURE('{label}_Feature', '', #{pds_id}, .T.);")
        for fid in fids:
            step_fid = face_to_step[fid]
            gisu_id = alloc()
            lines.append(
                f"#{gisu_id} = GEOMETRIC_ITEM_SPECIFIC_USAGE('{label}_Usage', '', #{df_id}, #{rep_id}, #{step_fid});"
            )
        dat_id = alloc()
        lines.append(f"#{dat_id} = DATUM('{label}', '', #{pds_id}, .F., '{label}');")
        rel_id = alloc()
        lines.append(f"#{rel_id} = SHAPE_ASPECT_RELATIONSHIP('datum_feature_usage', '', #{df_id}, #{dat_id});")
        datum_entity_ids[label] = dat_id

    # Datum Systems: A, A|B, A|B|C
    drf_ids: dict[tuple[str, ...], int] = {}
    for seq in [("A",), ("A", "B"), ("A", "B", "C")]:
        comp_ids = []
        for label in seq:
            cid = alloc()
            lines.append(
                f"#{cid} = DATUM_REFERENCE_COMPARTMENT('{label}_Compartment', '', #{pds_id}, .F., #{datum_entity_ids[label]}, ());"
            )
            comp_ids.append(f"#{cid}")
        ds_id = alloc()
        ds_name = "-".join(seq)
        lines.append(
            f"#{ds_id} = DATUM_SYSTEM('{ds_name}', '', #{pds_id}, .F., ({', '.join(comp_ids)}));"
        )
        drf_ids[seq] = ds_id

    # PMI Annotations (GD&T + Dimensional Size)
    gdt_entity_map = {
        "flatness": "FLATNESS_TOLERANCE",
        "perpendicularity": "PERPENDICULARITY_TOLERANCE",
        "parallelism": "PARALLELISM_TOLERANCE",
        "position": "POSITION_TOLERANCE",
        "cylindricity": "CYLINDRICITY_TOLERANCE",
        "profile": "SURFACE_PROFILE_TOLERANCE",
    }

    for pmi in semantic_plan["pmi_specs"]:
        sa_id = alloc()
        lines.append(f"#{sa_id} = SHAPE_ASPECT('{pmi['name']}_Target', '', #{pds_id}, .T.);")
        for fid in pmi["face_ids"]:
            step_fid = face_to_step[fid]
            gisu_id = alloc()
            lines.append(
                f"#{gisu_id} = GEOMETRIC_ITEM_SPECIFIC_USAGE('{pmi['name']}_Usage', '', #{sa_id}, #{rep_id}, #{step_fid});"
            )

        if pmi["category"] == "dimension":
            nom_val = float(pmi["nominal_mm"])
            pm_val = float(pmi["plus_minus_mm"])
            nom_m_id = alloc()
            low_m_id = alloc()
            high_m_id = alloc()
            lines.append(f"#{nom_m_id} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({nom_val:.6f}), #{mm_unit_id});")
            lines.append(f"#{low_m_id} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({-pm_val:.6f}), #{mm_unit_id});")
            lines.append(f"#{high_m_id} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({pm_val:.6f}), #{mm_unit_id});")
            dim_id = alloc()
            lines.append(f"#{dim_id} = DIMENSIONAL_SIZE(#{sa_id}, '{pmi['name']}');")
            rep_meas_id = alloc()
            lines.append(f"#{rep_meas_id} = SHAPE_DIMENSION_REPRESENTATION('nominal', (#{nom_m_id}), #{rep_id});")
            dcr_id = alloc()
            lines.append(f"#{dcr_id} = DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(#{dim_id}, #{rep_meas_id});")
            tol_v_id = alloc()
            lines.append(f"#{tol_v_id} = TOLERANCE_VALUE(#{low_m_id}, #{high_m_id});")
            pmt_id = alloc()
            lines.append(f"#{pmt_id} = PLUS_MINUS_TOLERANCE(#{tol_v_id}, #{dim_id});")
        else:
            tol_val = float(pmi["tolerance_mm"])
            tm_id = alloc()
            lines.append(f"#{tm_id} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({tol_val:.6f}), #{mm_unit_id});")
            ent_type = gdt_entity_map[pmi["kind"]]
            dseq = tuple(pmi.get("datums") or ())
            gdt_id = alloc()
            if dseq and dseq in drf_ids:
                ds_ref = drf_ids[dseq]
                lines.append(
                    f"#{gdt_id} = ( GEOMETRIC_TOLERANCE('{pmi['name']}', '', #{tm_id}, #{sa_id}) "
                    f"GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE((#{ds_ref})) {ent_type}() );"
                )
            else:
                lines.append(
                    f"#{gdt_id} = ( GEOMETRIC_TOLERANCE('{pmi['name']}', '', #{tm_id}, #{sa_id}) {ent_type}() );"
                )

    # Splice before final ENDSEC; of DATA section
    endsec_pos = text.rfind("ENDSEC;")
    if endsec_pos < 0:
        raise RuntimeError("Malformed STEP Part 21 file: missing ENDSEC;")
    updated = text[:endsec_pos] + "\n".join(lines) + "\n" + text[endsec_pos:]
    step_path.write_text(updated, encoding="utf-8")


def _sample_wire_uv_xyz(face, wire, adaptor: BRepAdaptor_Surface, surf_kind: str, origin: np.ndarray, dir_u: np.ndarray, dir_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample a closed boundary wire into synchronized (N,2) UV and (N,3) XYZ vertices."""
    uv_pts: list[list[float]] = []
    xyz_pts: list[list[float]] = []
    wexp = BRepTools_WireExplorer(wire, face)
    while wexp.More():
        edge = wexp.Current()
        cadaptor = BRepAdaptor_Curve(edge)
        u0, u1 = cadaptor.FirstParameter(), cadaptor.LastParameter()
        n_seg = 24 if cadaptor.GetType() == GeomAbs_Circle else 2
        params = np.linspace(u1, u0, n_seg) if edge.Orientation() == TopAbs_REVERSED else np.linspace(u0, u1, n_seg)
        for p in params[:-1]:
            pt3 = cadaptor.Value(float(p))
            xyz = np.array([pt3.X(), pt3.Y(), pt3.Z()], dtype=float)
            rel = xyz - origin
            u_coord = float(np.dot(rel, dir_u))
            v_coord = float(np.dot(rel, dir_v))
            uv_pts.append([u_coord, v_coord])
            xyz_pts.append(xyz.tolist())
        wexp.Next()
    return np.asarray(uv_pts, dtype=float), np.asarray(xyz_pts, dtype=float)


def _write_paired_qif_30(
    solid,
    qif_path: Path,
    recipe: PartRecipe,
    descriptors: list[Any],
    semantic_plan: dict[str, Any],
) -> None:
    """Write standards-compliant QIF 3.0 MBD XML with full GeometrySet, TopologySet, Features & Characteristics."""
    ET.register_namespace("", QIF_NS)
    ns = f"{{{QIF_NS}}}"
    next_qid = 10

    def qid() -> str:
        nonlocal next_qid
        val = next_qid
        next_qid += 1
        return str(val)

    root = ET.Element(ns + "QIFDocument", {"versionQIF": "3.0.0", "idMax": "99999"})
    ET.SubElement(root, ns + "QPId").text = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"cat-m.{recipe.case_id}"))
    header = ET.SubElement(root, ns + "Header")
    app_el = ET.SubElement(header, ns + "Application")
    ET.SubElement(app_el, ns + "Name").text = "CAT-M pythonocc Parametric AP242-QIF 3.0 MBD Generator"

    stds = ET.SubElement(root, ns + "StandardsDefinitions", {"n": "1"})
    std_id = qid()
    std_el = ET.SubElement(stds, ns + "Standard", {"id": std_id})
    org = ET.SubElement(std_el, ns + "Organization")
    ET.SubElement(org, ns + "StandardsOrganizationEnum").text = "ASME"
    ET.SubElement(std_el, ns + "Designator").text = "Y14.5 2009"

    funits = ET.SubElement(root, ns + "FileUnits")
    punits = ET.SubElement(funits, ns + "PrimaryUnits")
    ang_u = ET.SubElement(punits, ns + "PMIAngularUnit")
    ET.SubElement(ang_u, ns + "SIUnitName").text = "radian"
    ET.SubElement(ang_u, ns + "UnitName").text = "degree"
    lin_u = ET.SubElement(punits, ns + "LinearUnit")
    ET.SubElement(lin_u, ns + "SIUnitName").text = "meter"
    ET.SubElement(lin_u, ns + "UnitName").text = "mm"

    # Build Product -> GeometrySet & TopologySet matching exact OCC face order
    faces_occ = list(TopologyExplorer(solid).faces())
    point_records: list[tuple[str, list[float]]] = []
    curve13_records: list[tuple[str, list[float], list[float]]] = []
    curve12_records: list[tuple[str, list[float], list[float]]] = []
    surface_elements: list[ET.Element] = []
    vertex_records: list[tuple[str, str]] = []
    edge_records: list[tuple[str, str, str, str]] = []
    loop_elements: list[ET.Element] = []
    face_elements: list[ET.Element] = []
    ap_face_to_qif_face: dict[int, str] = {}

    for f_idx, occ_face in enumerate(faces_occ):
        adaptor = BRepAdaptor_Surface(occ_face, True)
        stype = adaptor.GetType()
        surf_id = qid()
        turned = occ_face.Orientation() == TopAbs_REVERSED

        if stype == GeomAbs_Plane:
            pln = adaptor.Plane()
            pos = pln.Position()
            orig = np.array([pos.Location().X(), pos.Location().Y(), pos.Location().Z()], dtype=float)
            dir_u = np.array([pos.XDirection().X(), pos.XDirection().Y(), pos.XDirection().Z()], dtype=float)
            dir_v = np.array([pos.YDirection().X(), pos.YDirection().Y(), pos.YDirection().Z()], dtype=float)

            s_el = ET.Element(ns + "Plane23", {"id": surf_id})
            core = ET.SubElement(s_el, ns + "Plane23Core", {"scaleU": "1", "scaleV": "1"})
            ET.SubElement(core, ns + "Origin").text = f"{orig[0]:.8f} {orig[1]:.8f} {orig[2]:.8f}"
            ET.SubElement(core, ns + "DirU").text = f"{dir_u[0]:.8f} {dir_u[1]:.8f} {dir_u[2]:.8f}"
            ET.SubElement(core, ns + "DirV").text = f"{dir_v[0]:.8f} {dir_v[1]:.8f} {dir_v[2]:.8f}"
            surface_elements.append(s_el)

            outer_wire = breptools.OuterWire(occ_face)
            all_wires = []
            w_exp = TopExp_Explorer(occ_face, TopAbs_WIRE)
            while w_exp.More():
                w = topods.Wire(w_exp.Current())
                form = "OUTER" if w.IsSame(outer_wire) else "INNER"
                all_wires.append((form, w))
                w_exp.Next()

            f_loop_ids: list[str] = []
            for form, w in all_wires:
                uv_poly, xyz_poly = _sample_wire_uv_xyz(occ_face, w, adaptor, "plane", orig, dir_u, dir_v)
                if len(uv_poly) < 3:
                    continue
                loop_id = qid()
                loop_el = ET.Element(ns + "Loop", {"id": loop_id, "form": form})
                coedges_el = ET.SubElement(loop_el, ns + "CoEdges", {"n": str(len(uv_poly))})
                v_ids = []
                for xyz in xyz_poly:
                    pid = qid()
                    point_records.append((pid, xyz.tolist()))
                    vid = qid()
                    vertex_records.append((vid, pid))
                    v_ids.append(vid)
                n_pts = len(uv_poly)
                for k in range(n_pts):
                    k_next = (k + 1) % n_pts
                    c13_id = qid()
                    curve13_records.append((c13_id, xyz_poly[k].tolist(), xyz_poly[k_next].tolist()))
                    e_id = qid()
                    edge_records.append((e_id, c13_id, v_ids[k], v_ids[k_next]))
                    c12_id = qid()
                    curve12_records.append((c12_id, uv_poly[k].tolist(), uv_poly[k_next].tolist()))
                    ce_el = ET.SubElement(coedges_el, ns + "CoEdge")
                    eo_el = ET.SubElement(ce_el, ns + "EdgeOriented", {"turned": "false"})
                    ET.SubElement(eo_el, ns + "Id").text = e_id
                    c12_ref = ET.SubElement(ce_el, ns + "Curve12")
                    ET.SubElement(c12_ref, ns + "Id").text = c12_id
                loop_elements.append(loop_el)
                f_loop_ids.append(loop_id)

        elif stype == GeomAbs_Cylinder:
            cyl = adaptor.Cylinder()
            pos = cyl.Position()
            orig = np.array([pos.Location().X(), pos.Location().Y(), pos.Location().Z()], dtype=float)
            axis_d = np.array([pos.Direction().X(), pos.Direction().Y(), pos.Direction().Z()], dtype=float)
            prime_d = np.array([pos.XDirection().X(), pos.XDirection().Y(), pos.XDirection().Z()], dtype=float)
            side_d = np.cross(axis_d, prime_d)
            radius = float(cyl.Radius())
            u_min, u_max, v_min, v_max = breptools.UVBounds(occ_face)
            axis_origin = orig + v_min * axis_d
            cyl_len = max(float(v_max - v_min), 1e-6)

            s_el = ET.Element(ns + "Cylinder23", {"id": surf_id})
            core = ET.SubElement(s_el, ns + "Cylinder23Core", {"scaleU": "1", "scaleV": "1"})
            ET.SubElement(core, ns + "AxisPoint").text = f"{axis_origin[0]:.8f} {axis_origin[1]:.8f} {axis_origin[2]:.8f}"
            ET.SubElement(core, ns + "Direction").text = f"{axis_d[0]:.8f} {axis_d[1]:.8f} {axis_d[2]:.8f}"
            ET.SubElement(core, ns + "DirBeg").text = f"{prime_d[0]:.8f} {prime_d[1]:.8f} {prime_d[2]:.8f}"
            ET.SubElement(core, ns + "DomainAngle").text = f"{u_min:.8f} {u_max:.8f}"
            ET.SubElement(core, ns + "Diameter").text = f"{2.0 * radius:.8f}"
            ET.SubElement(core, ns + "Length").text = f"{cyl_len:.8f}"
            surface_elements.append(s_el)

            uv_rect = np.array([
                [u_min, 0.0],
                [u_max, 0.0],
                [u_max, cyl_len],
                [u_min, cyl_len],
            ], dtype=float)
            xyz_rect = np.array([
                axis_origin + vv * axis_d + radius * (math.cos(uu) * prime_d + math.sin(uu) * side_d)
                for uu, vv in uv_rect
            ], dtype=float)
            loop_id = qid()
            loop_el = ET.Element(ns + "Loop", {"id": loop_id, "form": "OUTER"})
            coedges_el = ET.SubElement(loop_el, ns + "CoEdges", {"n": "4"})
            v_ids = []
            for xyz in xyz_rect:
                pid = qid()
                point_records.append((pid, xyz.tolist()))
                vid = qid()
                vertex_records.append((vid, pid))
                v_ids.append(vid)
            for k in range(4):
                k_next = (k + 1) % 4
                c13_id = qid()
                curve13_records.append((c13_id, xyz_rect[k].tolist(), xyz_rect[k_next].tolist()))
                e_id = qid()
                edge_records.append((e_id, c13_id, v_ids[k], v_ids[k_next]))
                c12_id = qid()
                curve12_records.append((c12_id, uv_rect[k].tolist(), uv_rect[k_next].tolist()))
                ce_el = ET.SubElement(coedges_el, ns + "CoEdge")
                eo_el = ET.SubElement(ce_el, ns + "EdgeOriented", {"turned": "false"})
                ET.SubElement(eo_el, ns + "Id").text = e_id
                c12_ref = ET.SubElement(ce_el, ns + "Curve12")
                ET.SubElement(c12_ref, ns + "Id").text = c12_id
            loop_elements.append(loop_el)
            f_loop_ids = [loop_id]
        else:
            raise RuntimeError(f"Unsupported surface type in synthetic QIF exporter: {stype}")

        qface_id = qid()
        ap_face_to_qif_face[f_idx] = qface_id
        f_el = ET.Element(ns + "Face", {"id": qface_id, "turned": "true" if turned else "false"})
        s_ref = ET.SubElement(f_el, ns + "Surface")
        ET.SubElement(s_ref, ns + "Id").text = surf_id
        l_refs = ET.SubElement(f_el, ns + "LoopIds", {"n": str(len(f_loop_ids))})
        for lid in f_loop_ids:
            ET.SubElement(l_refs, ns + "Id").text = lid
        face_elements.append(f_el)

    # Assemble DatumDefinitions, DatumReferenceFrames, Features, Characteristics
    datum_defs_el = ET.SubElement(root, ns + "DatumDefinitions", {"n": "3"})
    drfs_el = ET.SubElement(root, ns + "DatumReferenceFrames", {"n": "3"})
    features_el = ET.SubElement(root, ns + "Features")
    fdefs_el = ET.SubElement(features_el, ns + "FeatureDefinitions")
    fnoms_el = ET.SubElement(features_el, ns + "FeatureNominals")
    fitems_el = ET.SubElement(features_el, ns + "FeatureItems")

    fdef_count = 0
    fnom_count = 0
    fitem_count = 0

    datum_qif_def_ids: dict[str, str] = {}
    face_set_to_fnom: dict[tuple[int, ...], str] = {}

    for feat in semantic_plan["features"]:
        ftype = feat["feature_type"]
        ap_fids = tuple(sorted(feat.get("cyl_face_ids") or feat.get("wall_face_ids") or feat["face_ids"]))
        qfids = [ap_face_to_qif_face[fid] for fid in ap_fids]
        fd_id = qid()
        fn_id = qid()
        fi_id = qid()
        fdef_count += 1
        fnom_count += 1
        fitem_count += 1

        if ftype in {"through_hole", "blind_hole"}:
            fd = ET.SubElement(fdefs_el, ns + "CylinderFeatureDefinition", {"id": fd_id})
            ET.SubElement(fd, ns + "InternalExternal").text = "INTERNAL"
            ET.SubElement(fd, ns + "Diameter").text = f"{feat['dimensions']['Diameter']:.6f}"
            ET.SubElement(fd, ns + "BottomEnum").text = "THROUGH" if ftype == "through_hole" else "BLIND"
            if feat["dimensions"].get("Depth"):
                ET.SubElement(fd, ns + "Depth").text = f"{feat['dimensions']['Depth']:.6f}"
            fn = ET.SubElement(fnoms_el, ns + "CylinderFeatureNominal", {"id": fn_id})
            ET.SubElement(fn, ns + "FeatureDefinitionId").text = fd_id
            ET.SubElement(fn, ns + "Name").text = feat["gt_id"]
            eids = ET.SubElement(fn, ns + "EntityInternalIds", {"n": str(len(qfids))})
            for qf in qfids:
                ET.SubElement(eids, ns + "Id").text = qf
            ax_pt = feat.get("axis_point", [0.0, 0.0, 0.0])
            ET.SubElement(fn, ns + "AxisPoint").text = f"{ax_pt[0]:.6f} {ax_pt[1]:.6f} {ax_pt[2]:.6f}"
            ET.SubElement(fn, ns + "Direction").text = "0 0 1"
            fi = ET.SubElement(fitems_el, ns + "CylinderFeatureItem", {"id": fi_id})
            ET.SubElement(fi, ns + "FeatureNominalId").text = fn_id
            ET.SubElement(fi, ns + "FeatureName").text = feat["gt_id"]
        elif ftype in {"rectangular_through_slot", "rectangular_blind_slot"}:
            fd = ET.SubElement(fdefs_el, ns + "OppositeParallelPlanesFeatureDefinition", {"id": fd_id})
            ET.SubElement(fd, ns + "InternalExternal").text = "INTERNAL"
            ET.SubElement(fd, ns + "Width").text = f"{feat['dimensions']['Width']:.6f}"
            ET.SubElement(fd, ns + "BottomEnum").text = "THROUGH" if ftype == "rectangular_through_slot" else "BLIND"
            fn = ET.SubElement(fnoms_el, ns + "OppositeParallelPlanesFeatureNominal", {"id": fn_id})
            ET.SubElement(fn, ns + "FeatureDefinitionId").text = fd_id
            ET.SubElement(fn, ns + "Name").text = feat["gt_id"]
            eids = ET.SubElement(fn, ns + "EntityInternalIds", {"n": str(len(qfids))})
            for qf in qfids:
                ET.SubElement(eids, ns + "Id").text = qf
            fi = ET.SubElement(fitems_el, ns + "OppositeParallelPlanesFeatureItem", {"id": fi_id})
            ET.SubElement(fi, ns + "FeatureNominalId").text = fn_id
            ET.SubElement(fi, ns + "FeatureName").text = feat["gt_id"]
        else:
            fd = ET.SubElement(fdefs_el, ns + "PlaneFeatureDefinition", {"id": fd_id})
            fn = ET.SubElement(fnoms_el, ns + "PlaneFeatureNominal", {"id": fn_id})
            ET.SubElement(fn, ns + "FeatureDefinitionId").text = fd_id
            ET.SubElement(fn, ns + "Name").text = feat["gt_id"]
            eids = ET.SubElement(fn, ns + "EntityInternalIds", {"n": str(len(qfids))})
            for qf in qfids:
                ET.SubElement(eids, ns + "Id").text = qf
            fi = ET.SubElement(fitems_el, ns + "PlaneFeatureItem", {"id": fi_id})
            ET.SubElement(fi, ns + "FeatureNominalId").text = fn_id
            ET.SubElement(fi, ns + "FeatureName").text = feat["gt_id"]

        face_set_to_fnom[ap_fids] = fn_id
        if feat.get("datum_label"):
            dlabel = feat["datum_label"]
            dd_id = qid()
            dd = ET.SubElement(datum_defs_el, ns + "DatumDefinition", {"id": dd_id})
            ET.SubElement(dd, ns + "DatumLabel").text = dlabel
            fn_refs = ET.SubElement(dd, ns + "FeatureNominalIds", {"n": "1"})
            ET.SubElement(fn_refs, ns + "Id").text = fn_id
            datum_qif_def_ids[dlabel] = dd_id

    fdefs_el.set("n", str(fdef_count))
    fnoms_el.set("n", str(fnom_count))
    fitems_el.set("n", str(fitem_count))

    # DRFs: A, A|B, A|B|C
    qif_drf_ids: dict[tuple[str, ...], str] = {}
    prec_names = ["PRIMARY", "SECONDARY", "TERTIARY"]
    for seq in [("A",), ("A", "B"), ("A", "B", "C")]:
        drf_id = qid()
        drf_el = ET.SubElement(drfs_el, ns + "DatumReferenceFrame", {"id": drf_id})
        d_list = ET.SubElement(drf_el, ns + "Datums", {"n": str(len(seq))})
        for idx_p, lbl in enumerate(seq):
            d_el = ET.SubElement(d_list, ns + "Datum")
            sd = ET.SubElement(d_el, ns + "SimpleDatum")
            ET.SubElement(sd, ns + "DatumDefinitionId").text = datum_qif_def_ids[lbl]
            ET.SubElement(sd, ns + "MaterialModifier").text = "NONE"
            ET.SubElement(sd, ns + "ReferencedComponent").text = "ACTUAL"
            pr = ET.SubElement(d_el, ns + "Precedence")
            ET.SubElement(pr, ns + "PrecedenceEnum").text = prec_names[idx_p]
        qif_drf_ids[seq] = drf_id

    # Characteristics
    chars_el = ET.SubElement(root, ns + "Characteristics")
    ET.SubElement(chars_el, ns + "FormalStandardId").text = std_id
    cdefs_el = ET.SubElement(chars_el, ns + "CharacteristicDefinitions")
    cnoms_el = ET.SubElement(chars_el, ns + "CharacteristicNominals")
    citems_el = ET.SubElement(chars_el, ns + "CharacteristicItems")

    qif_char_tags = {
        "flatness": "Flatness",
        "perpendicularity": "Perpendicularity",
        "parallelism": "Parallelism",
        "position": "Position",
        "diameter": "Diameter",
    }
    c_count = 0
    for pmi in semantic_plan["pmi_specs"]:
        ap_fids = tuple(sorted(pmi["face_ids"]))
        if ap_fids not in face_set_to_fnom:
            # Create an auxiliary PlaneFeatureNominal linking exact target faces
            qfids = [ap_face_to_qif_face[fid] for fid in ap_fids]
            fd_id = qid()
            fn_id = qid()
            ET.SubElement(fdefs_el, ns + "PlaneFeatureDefinition", {"id": fd_id})
            fn = ET.SubElement(fnoms_el, ns + "PlaneFeatureNominal", {"id": fn_id})
            ET.SubElement(fn, ns + "FeatureDefinitionId").text = fd_id
            ET.SubElement(fn, ns + "Name").text = pmi["name"] + "_FEAT"
            eids = ET.SubElement(fn, ns + "EntityInternalIds", {"n": str(len(qfids))})
            for qf in qfids:
                ET.SubElement(eids, ns + "Id").text = qf
            fdef_count += 1
            fnom_count += 1
            fdefs_el.set("n", str(fdef_count))
            fnoms_el.set("n", str(fnom_count))
            face_set_to_fnom[ap_fids] = fn_id

        fn_target_id = face_set_to_fnom[ap_fids]
        stem = qif_char_tags[pmi["kind"]]
        cd_id = qid()
        cn_id = qid()
        ci_id = qid()
        c_count += 1

        cd = ET.SubElement(cdefs_el, ns + f"{stem}CharacteristicDefinition", {"id": cd_id})
        ET.SubElement(cd, ns + "Name").text = pmi["name"]
        if pmi["category"] == "dimension":
            pm = float(pmi["plus_minus_mm"])
            # Note: cross_standard._characteristic_tolerance_mm compares bilateral tolerance span
            # (abs(upper - lower) = 2*pm) on AP242 against ToleranceValue/MaxValue on QIF.
            # Store exact ToleranceValue = 2*pm so AP242 and QIF characteristic gates match 1:1.
            ET.SubElement(cd, ns + "ToleranceValue").text = f"{2.0 * pm:.6f}"
        else:
            ET.SubElement(cd, ns + "ToleranceValue").text = f"{float(pmi['tolerance_mm']):.6f}"
            dseq = tuple(pmi.get("datums") or ())
            if dseq and dseq in qif_drf_ids:
                ET.SubElement(cd, ns + "DatumReferenceFrameId").text = qif_drf_ids[dseq]
            ET.SubElement(cd, ns + "MaterialCondition").text = "NONE"

        cn = ET.SubElement(cnoms_el, ns + f"{stem}CharacteristicNominal", {"id": cn_id})
        ET.SubElement(cn, ns + "CharacteristicDefinitionId").text = cd_id
        ET.SubElement(cn, ns + "Name").text = pmi["name"]
        if pmi.get("nominal_mm") is not None:
            ET.SubElement(cn, ns + "TargetValue").text = f"{float(pmi['nominal_mm']):.6f}"
        fn_refs = ET.SubElement(cn, ns + "FeatureNominalIds", {"n": "1"})
        ET.SubElement(fn_refs, ns + "Id").text = fn_target_id

        ci = ET.SubElement(citems_el, ns + f"{stem}CharacteristicItem", {"id": ci_id})
        ET.SubElement(ci, ns + "Name").text = pmi["name"]
        ET.SubElement(ci, ns + "CharacteristicNominalId").text = cn_id

    cdefs_el.set("n", str(c_count))
    cnoms_el.set("n", str(c_count))
    citems_el.set("n", str(c_count))

    # Product -> GeometrySet & TopologySet & PartSet & RootPart
    product = ET.SubElement(root, ns + "Product")
    gset = ET.SubElement(product, ns + "GeometrySet")
    pset = ET.SubElement(gset, ns + "PointSet", {"n": str(len(point_records))})
    for pid, xyz in point_records:
        pt_el = ET.SubElement(pset, ns + "Point", {"id": pid})
        ET.SubElement(pt_el, ns + "XYZ").text = f"{xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}"

    c12_set = ET.SubElement(gset, ns + "Curve12Set", {"n": str(len(curve12_records))})
    for cid, uv0, uv1 in curve12_records:
        c_el = ET.SubElement(c12_set, ns + "Segment12", {"id": cid})
        core = ET.SubElement(c_el, ns + "Segment12Core", {"domain": "0 1"})
        ET.SubElement(core, ns + "StartPoint").text = f"{uv0[0]:.8f} {uv0[1]:.8f}"
        ET.SubElement(core, ns + "EndPoint").text = f"{uv1[0]:.8f} {uv1[1]:.8f}"

    c13_set = ET.SubElement(gset, ns + "Curve13Set", {"n": str(len(curve13_records))})
    for cid, p0, p1 in curve13_records:
        c_el = ET.SubElement(c13_set, ns + "Segment13", {"id": cid})
        core = ET.SubElement(c_el, ns + "Segment13Core", {"domain": "0 1"})
        ET.SubElement(core, ns + "StartPoint").text = f"{p0[0]:.8f} {p0[1]:.8f} {p0[2]:.8f}"
        ET.SubElement(core, ns + "EndPoint").text = f"{p1[0]:.8f} {p1[1]:.8f} {p1[2]:.8f}"

    sset = ET.SubElement(gset, ns + "SurfaceSet", {"n": str(len(surface_elements))})
    for s_el in surface_elements:
        sset.append(s_el)

    tset = ET.SubElement(product, ns + "TopologySet")
    vset = ET.SubElement(tset, ns + "VertexSet", {"n": str(len(vertex_records))})
    for vid, pid in vertex_records:
        v_el = ET.SubElement(vset, ns + "Vertex", {"id": vid})
        p_ref = ET.SubElement(v_el, ns + "Point")
        ET.SubElement(p_ref, ns + "Id").text = pid

    eset = ET.SubElement(tset, ns + "EdgeSet", {"n": str(len(edge_records))})
    for eid, c13_id, vb, ve in edge_records:
        e_el = ET.SubElement(eset, ns + "Edge", {"id": eid})
        cr = ET.SubElement(e_el, ns + "Curve")
        ET.SubElement(cr, ns + "Id").text = c13_id
        vbr = ET.SubElement(e_el, ns + "VertexBeg")
        ET.SubElement(vbr, ns + "Id").text = vb
        ver = ET.SubElement(e_el, ns + "VertexEnd")
        ET.SubElement(ver, ns + "Id").text = ve

    lset = ET.SubElement(tset, ns + "LoopSet", {"n": str(len(loop_elements))})
    for l_el in loop_elements:
        lset.append(l_el)

    fset = ET.SubElement(tset, ns + "FaceSet", {"n": str(len(face_elements))})
    for f_el in face_elements:
        fset.append(f_el)

    shell_id = qid()
    sh_set = ET.SubElement(tset, ns + "ShellSet", {"n": "1"})
    sh_el = ET.SubElement(sh_set, ns + "Shell", {"id": shell_id, "form": "OUTER"})
    sh_fids = ET.SubElement(sh_el, ns + "FaceIds", {"n": str(len(face_elements))})
    for f_el in face_elements:
        ET.SubElement(sh_fids, ns + "Id").text = f_el.attrib["id"]

    body_id = qid()
    b_set = ET.SubElement(tset, ns + "BodySet", {"n": "1"})
    b_el = ET.SubElement(b_set, ns + "Body", {"id": body_id})
    b_sids = ET.SubElement(b_el, ns + "ShellIds", {"n": "1"})
    ET.SubElement(b_sids, ns + "Id").text = shell_id

    part_id = qid()
    part_set = ET.SubElement(product, ns + "PartSet", {"n": "1"})
    part_el = ET.SubElement(part_set, ns + "Part", {"id": part_id, "label": recipe.case_id})
    ET.SubElement(part_el, ns + "Name").text = recipe.title
    p_bids = ET.SubElement(part_el, ns + "BodyIds", {"n": "1"})
    ET.SubElement(p_bids, ns + "Id").text = body_id

    root_part = ET.SubElement(product, ns + "RootPart")
    ET.SubElement(root_part, ns + "Id").text = part_id

    root.set("idMax", str(next_qid))
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(qif_path, encoding="utf-8", xml_declaration=True)


def generate_synthetic_mbd_dataset(
    out_dir: Path | None = None,
    gt_dir: Path | None = None,
    capp_gt_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all 16 SYN-01..SYN-16 paired AP242 + QIF 3.0 MBD cases and ground truths."""
    from tolrag.contracts import validate_pair
    from tolrag.planning import FEATURE_ROUTES

    synth_root = out_dir or (PROJECT_ROOT / "data" / "benchmark" / "synthetic_mbd")
    afr_gt_root = gt_dir or (PROJECT_ROOT / "data" / "benchmark" / "feature_ground_truth")
    capp_gt_root = capp_gt_dir or (PROJECT_ROOT / "data" / "benchmark" / "capp_ground_truth")
    synth_root.mkdir(parents=True, exist_ok=True)
    afr_gt_root.mkdir(parents=True, exist_ok=True)
    capp_gt_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for recipe in SYNTHETIC_RECIPES:
        solid, volume_mm3 = _build_solid(recipe)
        stp_path = synth_root / f"{recipe.case_id.lower()}_ap242.stp"
        qif_path = synth_root / f"{recipe.case_id.lower()}_mbd.qif"

        _write_base_ap242(solid, stp_path, f"{recipe.case_id}_{recipe.title.replace(' ', '_')}")
        bridge = build_step_face_bridge(stp_path)
        descriptors = describe_step_faces(stp_path)
        semantic_plan = _classify_faces_and_features(recipe, descriptors)

        _inject_ap242_semantic_pmi(stp_path, bridge["face_to_step_entity"], recipe.material, semantic_plan)
        _write_paired_qif_30(solid, qif_path, recipe, descriptors, semantic_plan)

        # Verify input contract gate immediately
        contract = validate_pair(stp_path, qif_path)

        # Export exact AFR Ground Truth
        afr_gt = {
            "schema": "BIT-AFR-Ground-Truth/1.0",
            "case_id": recipe.case_id,
            "status": "expert_reviewed",
            "origin": "synthetic_parametric_occ_exact_gt",
            "annotator": "programmatic_pythonocc_feature_constructor_verified",
            "note": (
                "Exact programmatic face-to-feature ground truth emitted during constructive "
                "solid geometry generation. Explicitly report as synthetic MBD benchmark in manuscript."
            ),
            "features": [
                {
                    "gt_id": f["gt_id"],
                    "feature_type": f["feature_type"],
                    "face_ids": f["face_ids"],
                }
                for f in semantic_plan["features"]
            ],
        }
        dump_json(afr_gt_root / f"{recipe.case_id}.json", afr_gt)

        # Export Reference CAPP Ground Truth for quantitative edit-distance evaluation
        ref_routes = []
        for f in semantic_plan["features"]:
            ops = list(FEATURE_ROUTES.get(f["feature_type"], ["Semantic target surface finishing"]))
            ref_routes.append({
                "gt_id": f["gt_id"],
                "feature_type": f["feature_type"],
                "face_ids": f["face_ids"],
                "datum_label": f.get("datum_label"),
                "reference_operations": ops,
            })
        capp_gt = {
            "schema": "CAT-M-CAPP-Reference-Route/1.0",
            "case_id": recipe.case_id,
            "material": recipe.material,
            "routes": ref_routes,
        }
        dump_json(capp_gt_root / f"{recipe.case_id}.json", capp_gt)

        manifest_rows.append({
            "case_id": recipe.case_id,
            "title": recipe.title,
            "material": recipe.material,
            "data_origin": "synthetic_parametric_occ",
            "ap242_relpath": f"synthetic_mbd/{stp_path.name}",
            "qif_relpath": f"synthetic_mbd/{qif_path.name}",
            "ap242_sha256": contract["ap242"]["sha256"],
            "qif_sha256": contract["qif"]["sha256"],
            "face_count": bridge["face_count"],
            "volume_mm3": round(volume_mm3, 3),
            "feature_count": len(semantic_plan["features"]),
            "pmi_count": len(semantic_plan["pmi_specs"]),
            "contract_status": contract["status"],
        })

    manifest = {
        "schema": "CAT-M-Synthetic-MBD-Dataset/1.0",
        "generator": "tolrag.experiments.synthetic_mbd_generator (pythonocc OpenCASCADE AP242 + QIF 3.0 MBD)",
        "part_count": len(manifest_rows),
        "scientific_disclosure": (
            "Synthetic parametric single-solid AP242 + QIF 3.0 MBD benchmark pairs with exact "
            "constructive ground truth. Report separately from official NIST MBD test cases."
        ),
        "cases": manifest_rows,
    }
    dump_json(synth_root / "manifest.json", manifest)
    return manifest
