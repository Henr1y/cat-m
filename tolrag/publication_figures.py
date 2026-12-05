from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


PALETTE = {
    "blue": "#0F4D92",
    "blue2": "#3775BA",
    "teal": "#42949E",
    "green": "#8BCF8B",
    "gold": "#D6A624",
    "red": "#B64342",
    "neutral": "#CFCECE",
    "dark": "#4D4D4D",
    "black": "#272727",
}


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, base: Path) -> list[str]:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [str(base.with_suffix(suffix)) for suffix in (".svg", ".pdf", ".png", ".tiff")]


def _panel(ax: plt.Axes, label: str, title: str) -> None:
    ax.text(-0.12, 1.06, label, transform=ax.transAxes, weight="bold", size=9)
    ax.set_title(title, loc="left", pad=5, weight="bold")


def _stage_display_name(name: str) -> str:
    """Return compact, non-ambiguous labels that fit a one-third-width panel."""
    aliases = {
        "Publication-grade case figures and source-data contract": "Figures",
        "CUDA AAGNet atomic feature recognition": "AAGNet",
        "Numerical predictive Skin Model Shape generation": "SMS",
        "AP242-QIF partition, candidate association and identity gate": "AP/QIF",
        "AF-to-MF consolidation and AP242 semantic join": "AF/MF",
        "QIF trimmed parametric geometry tessellation": "QIF mesh",
        "AP242 geometry, PMI and Datum semantic parsing": "AP parse",
        "AP242 schema, entity and Face bridge audit": "Schema",
        "AP242 analytic Face descriptors": "Descriptors",
        "QIF MBD Feature-Characteristic-Datum parsing": "QIF parse",
        "Unified semantic mesh and feature evidence packages": "Evidence",
        "KG/RAG-grounded bounded CAPP candidate generation": "Candidates",
        "Manufacturing-oriented tolerance risk and counterfactual feedback": "Feedback",
        "LLM-guided bounded manufacturing-error mechanism program": "SMS logic",
        "Deterministic validation of all CAPP candidates": "Validation",
        "Schema-constrained LLM+RAG CAPP selection": "Selection",
        "LLM CAPP reasoning narrative and risk audit": "Reasoning",
    }
    return aliases.get(name, name[:24])


def render_association_heatmap(
    cost_path: Path,
    crosswalk: dict[str, Any],
    case_id: str,
    output_dir: Path,
) -> list[str]:
    """AP242-QIF face-association cost matrix with accepted assignments marked.

    The matrix is intentionally rendered cell-exact (interpolation="nearest"):
    each cell is one candidate AP242-QIF face pair, so smoothing would fake
    information. Readability is improved by real face-ID ticks, hairline cell
    separation and open markers on the accepted assignment.
    """

    _style()
    payload = np.load(cost_path, allow_pickle=False)
    matrix = payload["cost_matrix"]
    ap242_ids = payload["ap242_face_ids"]
    qif_ids = payload["qif_face_ids"]
    assert np.all(np.isfinite(matrix)) and np.all(matrix >= 0), (
        "association costs must be finite and non-negative"
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    image = ax.imshow(
        np.log1p(matrix),
        cmap="magma",
        aspect="equal" if 0.5 <= matrix.shape[1] / max(matrix.shape[0], 1) <= 2.0 else "auto",
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=ax, shrink=0.85, pad=0.015)
    colorbar.set_label("ln(1 + association cost)", fontsize=7)

    # Accepted assignment overlay (result of the audited crosswalk).
    row_of_ap242 = {int(value): index for index, value in enumerate(ap242_ids)}
    col_of_qif = {int(value): index for index, value in enumerate(qif_ids)}
    accepted_rows, accepted_cols = [], []
    for qif_face, ap242_faces in (crosswalk.get("qif_face_to_ap242_faces") or {}).items():
        col = col_of_qif.get(int(qif_face))
        if col is None:
            continue
        for ap242_face in ap242_faces:
            row = row_of_ap242.get(int(ap242_face))
            if row is not None:
                accepted_rows.append(row)
                accepted_cols.append(col)
    if accepted_rows:
        ax.scatter(
            accepted_cols,
            accepted_rows,
            marker="s",
            s=14,
            facecolors="none",
            edgecolors="#3ADCD0",
            linewidths=0.7,
            label=f"Accepted assignment ({len(accepted_rows)})",
        )
        ax.legend(loc="upper right", fontsize=6.4, framealpha=0.9, frameon=True)

    def _sparse_ticks(ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
        step = max(1, int(np.ceil(len(ids) / 14)))
        positions = np.arange(0, len(ids), step)
        return positions, [str(int(ids[position])) for position in positions]

    x_positions, x_labels = _sparse_ticks(qif_ids)
    y_positions, y_labels = _sparse_ticks(ap242_ids)
    ax.set_xticks(x_positions, x_labels, rotation=90, fontsize=5.4)
    ax.set_yticks(y_positions, y_labels, fontsize=5.4)
    ax.set_xlabel("QIF Face ID")
    ax.set_ylabel("AP242 Face ID")
    ax.set_title(
        f"{case_id} — AP242–QIF face-association cost matrix "
        f"({matrix.shape[0]}×{matrix.shape[1]} candidate pairs)",
        fontsize=8,
        fontweight="bold",
        loc="left",
    )
    fig.text(
        0.005,
        0.005,
        "One cell = one candidate AP242-QIF face pair (cell-exact rendering; darker = lower cost). "
        "Open squares mark the audited accepted assignment.",
        fontsize=5.6,
        color="#4D4D4D",
    )
    return _save(fig, output_dir / "association_cost_heatmap")


def generate_case_figures(result: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)
    case_id = result.get("case_id", result.get("job_id", "case"))
    mbd = result["mbd"]
    qif_stats = mbd.get("qif_mbd", {}).get("statistics", {})
    ap_stats = mbd.get("statistics", {})
    association = mbd.get("cross_standard", {}).get("association", {})
    capp = result["capp"]
    skin = result["skin"]
    feedback = result["tolerance_feedback"]

    fig = plt.figure(figsize=(7.2, 5.8))
    grid = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.48)
    ax = fig.add_subplot(grid[0, 0])
    labels = ["Faces", "Characteristics", "Datums"]
    ap_values = [
        ap_stats.get("face_count", len(mbd.get("faces", []))),
        ap_stats.get("pmi_count", len(mbd.get("pmi_annotations", []))),
        ap_stats.get("datum_count", len(mbd.get("datum_definitions", []))),
    ]
    qif_values = [
        qif_stats.get("face_count", 0),
        qif_stats.get("characteristic_count", 0),
        qif_stats.get("datum_count", 0),
    ]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, ap_values, 0.36, color=PALETTE["blue"], label="AP242")
    ax.bar(x + 0.18, qif_values, 0.36, color=PALETTE["teal"], label="QIF")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Count")
    ax.legend()
    _panel(ax, "a", "Paired semantic content")

    ax = fig.add_subplot(grid[0, 1])
    status_order = ["exact", "semantically_equivalent", "partial", "ambiguous", "unmapped"]
    counts = association.get("status_counts", {})
    values = [counts.get(key, 0) for key in status_order]
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["gold"], PALETTE["red"], PALETTE["neutral"]]
    ax.barh(np.arange(len(status_order)), values, color=colors)
    ax.set_yticks(np.arange(len(status_order)), ["Exact", "Equivalent", "Partial", "Ambiguous", "Unmapped"])
    ax.invert_yaxis()
    ax.set_xlabel("AP242 faces")
    _panel(ax, "b", "Cross-standard association")

    ax = fig.add_subplot(grid[0, 2])
    process_counts = Counter(item.get("process_id", "unknown") for item in capp.get("operations", []))
    process_rows = process_counts.most_common(8)
    ax.barh(
        np.arange(len(process_rows)),
        [item[1] for item in process_rows],
        color=PALETTE["blue2"],
    )
    ax.set_yticks(np.arange(len(process_rows)), [item[0].replace("_", " ") for item in process_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Operations")
    _panel(ax, "c", "Selected CAPP process classes")

    ax = fig.add_subplot(grid[1, 0])
    pv = np.asarray([item.get("predicted_peak_to_valley_mm", 0.0) * 1000 for item in skin.get("face_metrics", [])])
    if len(pv):
        ax.hist(pv, bins=min(18, max(6, int(np.sqrt(len(pv))))), color=PALETTE["teal"], edgecolor="white")
        ax.axvline(float(np.median(pv)), color=PALETTE["black"], lw=1.1, ls="--", label="Median")
        ax.legend()
    ax.set_xlabel("Predicted peak-to-valley (µm)")
    ax.set_ylabel("Faces")
    _panel(ax, "d", "Predictive SMS distribution")

    ax = fig.add_subplot(grid[1, 1])
    assessed = [
        item
        for item in feedback.get("characteristics", [])
        if item.get("tolerance_utilization") is not None
    ]
    risks = {"low": PALETTE["green"], "medium": PALETTE["gold"], "high": PALETTE["red"]}
    for index, item in enumerate(assessed):
        ax.scatter(index, item["tolerance_utilization"], s=13, color=risks.get(item["risk"], PALETTE["neutral"]), edgecolor="white", linewidth=0.3)
    ax.axhline(1.0, color=PALETTE["red"], lw=1, ls="--")
    ax.axhline(0.75, color=PALETTE["gold"], lw=0.8, ls=":")
    ax.set_xlabel("Assessed characteristics")
    ax.set_ylabel("Tolerance utilization")
    ax.set_ylim(bottom=0)
    _panel(ax, "e", "Manufacturing-oriented risk screen")

    ax = fig.add_subplot(grid[1, 2])
    stages = result.get("stage_trace", [])
    stage_rows = sorted(stages, key=lambda item: float(item.get("seconds", 0)), reverse=True)[:8]
    ax.barh(
        np.arange(len(stage_rows)),
        [item.get("seconds", 0) for item in stage_rows],
        color=PALETTE["dark"],
    )
    ax.set_yticks(
        np.arange(len(stage_rows)),
        [_stage_display_name(str(item.get("name", ""))) for item in stage_rows],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Runtime (s)")
    _panel(ax, "f", "Dominant pipeline stages")
    fig.suptitle(f"{case_id}: traceable AP242–QIF–CAPP–SMS evidence", y=1.01, size=10, weight="bold")
    fig.subplots_adjust(top=0.92)
    overview = _save(fig, output_dir / "case_evidence")

    cost_path_value = mbd.get("cross_standard", {}).get("cost_matrix_path")
    cost_path = Path(cost_path_value) if cost_path_value else None
    if cost_path is not None and cost_path.is_file():
        heatmap = render_association_heatmap(
            cost_path,
            mbd.get("cross_standard", {}),
            case_id,
            output_dir,
        )
    else:
        fig, ax = plt.subplots(figsize=(4.1, 3.3))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "QIF absent\nassociation cost matrix not computed",
            ha="center",
            va="center",
            fontsize=9,
            color="#4D4D4D",
        )
        _panel(ax, "a", f"{case_id} AP242-only mode")
        heatmap = _save(fig, output_dir / "association_cost_heatmap")

    contract = {
        "core_conclusion": (
            "Paired AP242 design evidence and QIF quality semantics form an auditable semantic mesh "
            "that supports constrained CAPP, predictive SMS and tolerance-risk screening."
        ),
        "archetype": "asymmetric mixed-modality figure",
        "target": "CAD/high-impact manufacturing manuscript",
        "backend": "Python/matplotlib",
        "final_width_in": 7.2,
        "panels": {
            "a": "paired semantic content",
            "b": "face association evidence",
            "c": "CAPP process composition",
            "d": "SMS numerical output",
            "e": "reverse tolerance screen",
            "f": "computational trace",
        },
        "reviewer_risk": (
            "No QIF Results or measured surface truth are present; SMS panels show predictions, not validation."
        ),
    }
    (output_dir / "figure_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"case_evidence": overview, "association_heatmap": heatmap, "contract": contract}


def generate_workflow_figure(output_dir: Path) -> list[str]:
    """CAD/CIRP-style single-panel technical route (Fig. 1 candidate).

    Layout discipline: every stage band shares one inner grid (uniform card
    gaps computed, not hand-placed), every card has exactly one unique icon
    drawn with one stroke weight, arrows are neutral except the two loop
    directions (blue forward / red feedback).
    """

    _style()
    fig, ax = plt.subplots(figsize=(7.2, 9.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 17.55)
    ax.axis("off")

    blue = "#1F4E79"
    teal = "#0E7C7B"
    violet = "#5B4B8A"
    gold = "#A9721F"
    red = "#A94442"
    ink = "#20303B"
    muted = "#5A6771"
    arrow_gray = "#46535D"

    BAND_X, BAND_W = 0.75, 10.5
    PAD = 0.32
    INNER_X, INNER_W = BAND_X + PAD, BAND_W - 2 * PAD
    HUB_X, HUB_W = 2.3, 7.4

    def band(y: float, height: float, tint: str, title: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (BAND_X, y),
                BAND_W,
                height,
                boxstyle="round,pad=0.05,rounding_size=0.16",
                facecolor=tint,
                edgecolor="#DDE4EA",
                linewidth=0.7,
                zorder=0,
            )
        )
        ax.text(
            INNER_X,
            y + height - 0.13,
            title,
            fontsize=5.6,
            color=muted,
            va="top",
            weight="bold",
            zorder=3,
        )

    def row_positions(count: int, width: float) -> list[float]:
        gap = (INNER_W - count * width) / max(count - 1, 1)
        return [INNER_X + index * (width + gap) for index in range(count)]

    # ---- unique icon set: one glyph per card, constant stroke weight ----
    LW = 0.85

    ZI = 4  # icons must sit above the white card face (zorder=2)

    def _ipatch(patch):
        patch.set_zorder(ZI)
        ax.add_patch(patch)

    def _iline(xs, ys, color, lw):
        ax.plot(xs, ys, color=color, lw=lw, zorder=ZI, solid_capstyle="round")

    def icon(kind: str, x: float, y: float, color: str) -> None:
        if kind == "doc":  # AP242 source
            _ipatch(Rectangle((x - 0.15, y - 0.21), 0.30, 0.42, fill=False, ec=color, lw=LW))
            _ipatch(Polygon([[x + 0.05, y + 0.21], [x + 0.15, y + 0.11], [x + 0.05, y + 0.11]], fill=False, ec=color, lw=LW * 0.85, closed=True))
            for dy in (0.02, -0.06, -0.13):
                _iline([x - 0.09, x + 0.07], [y + dy, y + dy], color, LW * 0.7)
        elif kind == "doc_check":  # QIF source
            _ipatch(Rectangle((x - 0.15, y - 0.21), 0.30, 0.42, fill=False, ec=color, lw=LW))
            _iline([x - 0.08, x - 0.02, x + 0.10], [y - 0.02, y - 0.10, y + 0.09], color, LW * 1.15)
        elif kind == "cube":  # B-Rep topology
            top = np.asarray([[x - 0.16, y + 0.07], [x, y + 0.17], [x + 0.16, y + 0.07], [x, y - 0.03]])
            _iline(top[[0, 1, 2, 3, 0], 0], top[[0, 1, 2, 3, 0], 1], color, LW)
            for px, py in ((-0.16, 0.07), (0.0, -0.03), (0.16, 0.07)):
                _iline([x + px, x + px], [y + py, y + py - 0.17], color, LW)
            _iline([x - 0.16, x, x + 0.16], [y - 0.10, y - 0.20, y - 0.10], color, LW)
        elif kind == "gnn":  # AAGNet: 2-2-1 message-passing motif
            layer0 = [(x - 0.18, y + 0.11), (x - 0.18, y - 0.11)]
            layer1 = [(x + 0.01, y + 0.11), (x + 0.01, y - 0.11)]
            layer2 = [(x + 0.19, y)]
            for x0, y0 in layer0:
                for x1, y1 in layer1:
                    _iline([x0, x1], [y0, y1], color, LW * 0.55)
            for x1, y1 in layer1:
                _iline([x1, layer2[0][0]], [y1, layer2[0][1]], color, LW * 0.55)
            for px, py in layer0 + layer1 + layer2:
                _ipatch(Circle((px, py), 0.037, fc="white", ec=color, lw=LW * 0.9))
        elif kind == "parser":  # PMI/GD&T parser
            ax.text(x, y, "{ }", ha="center", va="center", fontsize=8.5, color=color, weight="bold", zorder=ZI)
        elif kind == "surface":  # QIF trimmed surfaces
            u = np.linspace(-0.18, 0.18, 40)
            for dy in (-0.10, 0.02, 0.14):
                _iline(x + u, y + dy + 0.05 * np.sin(u * 9.0), color, LW * 0.85)
        elif kind == "linkgraph":  # cross-standard hub
            left = [(x - 0.16, y + 0.13), (x - 0.16, y - 0.13)]
            right = [(x + 0.16, y + 0.15), (x + 0.16, y), (x + 0.16, y - 0.15)]
            for lx, ly in left:
                for rx, ry in right:
                    _iline([lx, rx], [ly, ry], color, LW * 0.55)
            for px, py in left + right:
                _ipatch(Circle((px, py), 0.036, fc="white", ec=color, lw=LW * 0.9))
        elif kind == "mesh":  # ANSYS mesh
            for x0 in (x - 0.19, x - 0.03, x + 0.13):
                _ipatch(Polygon([[x0, y - 0.12], [x0 + 0.16, y - 0.12], [x0 + 0.08, y + 0.05]], fill=False, ec=color, lw=LW * 0.8, closed=True))
            _ipatch(Polygon([[x - 0.11, y + 0.05], [x + 0.05, y + 0.05], [x - 0.03, y - 0.12]], fill=False, ec=color, lw=LW * 0.8, closed=True))
        elif kind == "map":  # Face -> triangle mapping
            _ipatch(Rectangle((x - 0.22, y - 0.08), 0.15, 0.15, fill=False, ec=color, lw=LW))
            arrow_patch = FancyArrowPatch((x - 0.04, y), (x + 0.07, y), arrowstyle="-|>", mutation_scale=5, color=color, lw=LW * 0.8)
            arrow_patch.set_zorder(ZI)
            ax.add_patch(arrow_patch)
            _ipatch(Polygon([[x + 0.09, y - 0.08], [x + 0.23, y - 0.08], [x + 0.16, y + 0.08]], fill=False, ec=color, lw=LW, closed=True))
        elif kind == "meshtag":  # PMI/Datum mesh artefact
            _ipatch(Polygon([[x - 0.18, y - 0.11], [x - 0.02, y - 0.11], [x - 0.10, y + 0.06]], fill=False, ec=color, lw=LW * 0.8, closed=True))
            _ipatch(Polygon([[x - 0.02, y - 0.11], [x + 0.14, y - 0.11], [x + 0.06, y + 0.06]], fill=False, ec=color, lw=LW * 0.8, closed=True))
            _ipatch(Circle((x + 0.14, y + 0.12), 0.05, fc=color, ec=color))
        elif kind == "db":  # KG/RAG store: cylinder
            _ipatch(mpl.patches.Ellipse((x, y + 0.12), 0.34, 0.13, fill=False, ec=color, lw=LW * 0.9))
            _ipatch(mpl.patches.Arc((x, y - 0.12), 0.34, 0.13, theta1=180, theta2=360, ec=color, lw=LW * 0.9))
            _iline([x - 0.17, x - 0.17], [y - 0.12, y + 0.12], color, LW * 0.9)
            _iline([x + 0.17, x + 0.17], [y - 0.12, y + 0.12], color, LW * 0.9)
        elif kind in {"chipA", "chipB"}:  # the two LLM agents
            _ipatch(FancyBboxPatch((x - 0.15, y - 0.15), 0.30, 0.30, boxstyle="round,pad=0.015,rounding_size=0.05", fill=False, ec=color, lw=LW))
            for offset in (-0.08, 0.0, 0.08):
                _iline([x + offset, x + offset], [y + 0.165, y + 0.225], color, LW * 0.7)
                _iline([x + offset, x + offset], [y - 0.225, y - 0.165], color, LW * 0.7)
            ax.text(x, y, kind[-1], ha="center", va="center", fontsize=6.2, color=color, weight="bold", zorder=ZI)
        elif kind == "clip":  # CAPP plan
            _ipatch(Rectangle((x - 0.14, y - 0.19), 0.28, 0.36, fill=False, ec=color, lw=LW))
            _ipatch(Rectangle((x - 0.06, y + 0.13), 0.12, 0.07, fc="white", ec=color, lw=LW * 0.8))
            for dy in (0.03, -0.05, -0.12):
                _iline([x - 0.08, x + 0.08], [y + dy, y + dy], color, LW * 0.7)
        elif kind == "wave":  # SMS synthesis
            u = np.linspace(-0.19, 0.19, 60)
            _iline(x + u, y + 0.10 * np.sin(u * 40), color, LW)
        elif kind == "surfwave":  # predictive SMS
            u = np.linspace(-0.19, 0.19, 60)
            for dy, phase in ((0.07, 0.0), (-0.07, 1.4)):
                _iline(x + u, y + dy + 0.06 * np.sin(u * 32 + phase), color, LW * 0.9)
        elif kind == "gauge":  # virtual metrology
            _ipatch(mpl.patches.Arc((x, y - 0.06), 0.40, 0.40, theta1=0, theta2=180, ec=color, lw=LW))
            _iline([x, x + 0.11], [y - 0.06, y + 0.08], color, LW)
            _ipatch(Circle((x, y - 0.06), 0.030, fc=color, ec=color))
        elif kind == "warn":  # tolerance risk
            _ipatch(Polygon([[x - 0.17, y - 0.15], [x + 0.17, y - 0.15], [x, y + 0.17]], fill=False, ec=color, lw=LW, closed=True))
            _iline([x, x], [y + 0.07, y - 0.04], color, LW)
            _ipatch(Circle((x, y - 0.095), 0.021, fc=color, ec=color))
        elif kind == "loop":  # tolerance feedback
            _ipatch(mpl.patches.Arc((x, y), 0.32, 0.32, theta1=-40, theta2=250, ec=color, lw=LW))
            arrow_patch = FancyArrowPatch((x + 0.155, y - 0.065), (x + 0.10, y - 0.135), arrowstyle="-|>", mutation_scale=5, color=color, lw=LW * 0.8)
            arrow_patch.set_zorder(ZI)
            ax.add_patch(arrow_patch)
        elif kind == "browser":  # local web interface
            _ipatch(Rectangle((x - 0.19, y - 0.14), 0.38, 0.28, fill=False, ec=color, lw=LW))
            _iline([x - 0.19, x + 0.19], [y + 0.06, y + 0.06], color, LW * 0.8)
            _ipatch(Circle((x - 0.14, y + 0.10), 0.018, fc=color, ec=color))

    def card(
        x: float,
        y: float,
        width: float,
        height: float,
        label: str,
        color: str,
        icon_kind: str,
        *,
        subtitle: str = "",
        fill: str = "#FFFFFF",
        fontsize: float = 6.2,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=fill,
                edgecolor=color,
                linewidth=1.0,
                zorder=2,
            )
        )
        icon(icon_kind, x + 0.40, y + height / 2, color)
        text_x = x + 0.74
        if subtitle:
            ax.text(text_x, y + height / 2 + 0.11, label, ha="left", va="center", fontsize=fontsize, color=color, weight="bold", zorder=3)
            ax.text(text_x, y + height / 2 - 0.15, subtitle, ha="left", va="center", fontsize=5.2, color=muted, zorder=3)
        else:
            ax.text(text_x, y + height / 2, label, ha="left", va="center", fontsize=fontsize, color=color, weight="bold", zorder=3)

    def arrow(start: tuple[float, float], end: tuple[float, float], *, color: str = arrow_gray, rad: float = 0.0, lw: float = 0.9) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=7.5,
                linewidth=lw,
                color=color,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=2.5,
                shrinkB=2.5,
                zorder=1,
            )
        )

    # ------------------------------------------------------------- title
    ax.text(6.0, 17.28, "Traceable LLM–RAG reasoning from tolerance semantics to CAPP and SMS", ha="center", fontsize=9.4, weight="bold", color=ink)
    ax.text(6.0, 16.98, "Tolerance-oriented manufacturing  ↔  manufacturing-oriented tolerancing", ha="center", fontsize=6.4, color=muted)

    # -------------------------------------------------------- source row
    SRC_Y, SRC_H, SRC_W = 15.62, 0.80, 4.70
    src_ap242_x, src_qif_x = 0.85, 6.45
    card(src_ap242_x, SRC_Y, SRC_W, SRC_H, "STEP AP242 MBD", blue, "doc", subtitle="B-Rep + semantic PMI / Datum")
    card(src_qif_x, SRC_Y, SRC_W, SRC_H, "QIF 3.x MBD", teal, "doc_check", subtitle="Feature + Characteristic + Datum")

    # ------------------------------------------------------------ band I
    B1_Y, B1_H = 13.20, 2.00
    band(B1_Y, B1_H, "#F5F8FB", "I · MULTI-STANDARD SEMANTIC PERCEPTION")
    C1_W, C1_H, C1_Y = 2.35, 0.95, 13.50
    c1_xs = row_positions(4, C1_W)
    c1_centers = [x + C1_W / 2 for x in c1_xs]
    card(c1_xs[0], C1_Y, C1_W, C1_H, "B-Rep / Face", blue, "cube", subtitle="OCC topology")
    card(c1_xs[1], C1_Y, C1_W, C1_H, "AAGNet AF → MF", blue, "gnn", subtitle="neural AF recognition")
    card(c1_xs[2], C1_Y, C1_W, C1_H, "PMI/GD&T parser", violet, "parser", subtitle="AP242 + QIF GD&T")
    card(c1_xs[3], C1_Y, C1_W, C1_H, "QIF geometry", teal, "surface", subtitle="trimmed surfaces")
    c1_top = C1_Y + C1_H
    arrow((src_ap242_x + 1.30, SRC_Y), (c1_centers[0], c1_top), color=blue, rad=-0.06)
    arrow((src_ap242_x + 3.40, SRC_Y), (c1_centers[2] - 0.28, c1_top), color=blue, rad=0.10)
    arrow((src_qif_x + 1.30, SRC_Y), (c1_centers[2] + 0.28, c1_top), color=teal, rad=-0.08)
    arrow((src_qif_x + 3.40, SRC_Y), (c1_centers[3], c1_top), color=teal, rad=0.06)
    arrow((c1_xs[0] + C1_W, C1_Y + C1_H / 2), (c1_xs[1], C1_Y + C1_H / 2), color=blue)

    # ------------------------------------------- cross-standard hub card
    HUB1_Y, HUB1_H = 12.00, 0.90
    card(
        HUB_X,
        HUB1_Y,
        HUB_W,
        HUB1_H,
        "Cross-standard semantic graph + QIF metrology gate",
        violet,
        "linkgraph",
        subtitle="AP242 Face ↔ QIF Face ↔ PMI/Datum · geometry conflict → MF demoted to review",
        fontsize=6.3,
    )
    hub1_top = HUB1_Y + HUB1_H
    for center, target in zip(c1_centers, (4.4, 5.4, 6.6, 7.6)):
        arrow((center, C1_Y), (target, hub1_top), color=violet, rad=0.05 if center < 6 else -0.05)

    # ----------------------------------------------------------- band II
    B2_Y, B2_H = 9.70, 1.95
    band(B2_Y, B2_H, "#F3F8F8", "II · SEMANTICS-TO-MESH PROJECTION (EXPLICIT INTERMEDIATE RESULT)")
    C2_H, C2_Y = 0.95, 10.02
    w1, w2, w3 = 2.75, 3.80, 2.75
    gap2 = (INNER_W - (w1 + w2 + w3)) / 2
    x1 = INNER_X
    x2 = x1 + w1 + gap2
    x3 = x2 + w2 + gap2
    card(x1, C2_Y, w1, C2_H, "ANSYS surface mesh", blue, "mesh", subtitle="SOLID187 exterior triangles")
    card(x2, C2_Y, w2, C2_H, "QIF Face → triangle mapping", teal, "map", subtitle="analytic residual + domain + topology")
    card(x3, C2_Y, w3, C2_H, "PMI/Datum mesh", violet, "meshtag", subtitle="GLB + NPZ + triangle CSV")
    arrow((6.0, HUB1_Y), (x2 + w2 / 2, C2_Y + C2_H), color=violet)
    arrow((x1 + w1, C2_Y + C2_H / 2), (x2, C2_Y + C2_H / 2), color=teal)
    arrow((x2 + w2, C2_Y + C2_H / 2), (x3, C2_Y + C2_H / 2), color=violet)
    ax.text(x1 + w1 / 2, B2_Y + 0.14, "ANSYS", ha="center", fontsize=5.2, color=blue, weight="bold")
    ax.text(x2 + w2 / 2, B2_Y + 0.14, "MATLAB / Python", ha="center", fontsize=5.2, color=teal, weight="bold")

    # ----------------------------------------------------- KG/RAG hub
    HUB2_Y, HUB2_H = 8.52, 0.82
    card(
        HUB_X,
        HUB2_Y,
        HUB_W,
        HUB2_H,
        "Evidence packages + hybrid retrieval (KG / RAG)",
        teal,
        "db",
        subtitle="bge-m3 dense retrieval + conditioned KG subgraph · capability windows · traceable IDs",
        fontsize=6.3,
    )
    arrow((6.0, B2_Y), (6.0, HUB2_Y + HUB2_H), color=teal)

    # ---------------------------------------------------------- band III
    B3_Y, B3_H = 4.15, 3.95
    band(B3_Y, B3_H, "#FAF7F1", "III · BOUNDED LLM REASONING, ERROR PROGRAM AND SEQUENTIAL SMS")
    A_Y, A_H = 6.95, 0.75
    card(HUB_X, A_Y, HUB_W, A_H, "LLM agent A — schema-constrained CAPP reasoning", gold, "chipA", subtitle="evidence tools → candidate routes → deterministic audit → selection")
    arrow((6.0, HUB2_Y), (6.0, A_Y + A_H), color=gold)
    P_Y, P_H = 6.05, 0.70
    card(3.10, P_Y, 5.80, P_H, "CAPP: setup–resource–process–inspection plan", blue, "clip", subtitle="machine + tool + parameter windows + PMI/QIF traceability")
    arrow((6.0, A_Y), (6.0, P_Y + P_H), color=blue)
    Bb_Y, Bb_H = 5.15, 0.70
    card(HUB_X, Bb_Y, HUB_W, Bb_H, "Manufacturing-error program + bounded LLM selection", gold, "chipB", subtitle="setup · machine geometry/thermal · fixture · tool · systematic/random · scale [0.5, 1.5]")
    arrow((6.0, P_Y), (6.0, Bb_Y + Bb_H), color=gold)
    S_Y, S_H = 4.42, 0.48
    card(3.10, S_Y, 5.80, S_H, "Sequential SMS: CAPP stages + companion-plane audit + Gaussian-KL", teal, "wave", fontsize=5.6)
    arrow((6.0, Bb_Y), (6.0, S_Y + S_H), color=teal)

    # ----------------------------------------------------------- band IV
    B4_Y, B4_H = 1.50, 2.32
    band(B4_Y, B4_H, "#FBF5F4", "IV · PREDICTION, RISK AND CLOSED-LOOP EVIDENCE")
    C4_W, C4_H, C4_Y = 2.32, 0.85, 2.52
    c4_xs = row_positions(4, C4_W)
    card(c4_xs[0], C4_Y, C4_W, C4_H, "Predictive SMS", teal, "surfwave", subtitle="signed · contrast")
    card(c4_xs[1], C4_Y, C4_W, C4_H, "Virtual metrology", blue, "gauge", subtitle="size · form · position")
    card(c4_xs[2], C4_Y, C4_W, C4_H, "Tolerance risk", red, "warn", subtitle="utilization · pass/fail")
    card(c4_xs[3], C4_Y, C4_W, C4_H, "GPS closure", red, "loop", subtitle="retain · revise · rerun")
    # orthogonal routing along the band's left padding: stays clear of the
    # band title and enters the Predictive SMS card on its left edge.
    elbow_y = (B3_Y + B4_Y + B4_H) / 2
    rail_x = (BAND_X + INNER_X) / 2
    entry_y = C4_Y + C4_H / 2
    ax.plot([6.0, 6.0], [S_Y, elbow_y], color=teal, lw=0.9, zorder=1)
    ax.plot([6.0, rail_x], [elbow_y, elbow_y], color=teal, lw=0.9, zorder=1)
    ax.plot([rail_x, rail_x], [elbow_y, entry_y], color=teal, lw=0.9, zorder=1)
    ax.add_patch(FancyArrowPatch((rail_x, entry_y), (c4_xs[0] - 0.02, entry_y), arrowstyle="-|>", mutation_scale=7.5, color=teal, lw=0.9, zorder=1))
    for left, right in ((0, 1), (1, 2), (2, 3)):
        arrow((c4_xs[left] + C4_W, C4_Y + C4_H / 2), (c4_xs[right], C4_Y + C4_H / 2), color=red if right >= 2 else blue)
    W_Y, W_H = 1.66, 0.50
    card(HUB_X, W_Y, HUB_W, W_H, "Local web evidence: mapped mesh · CAPP · 3D deviation · closure · provenance", blue, "browser", fontsize=5.7, fill="#F8FAFD")
    arrow((6.0, C4_Y), (6.0, W_Y + W_H), color=blue)

    # ------------------------------------------------- closed-loop rails
    fb_x = 11.42
    fb_start_y = C4_Y + C4_H / 2
    fb_end_y = SRC_Y + SRC_H / 2
    ax.plot([c4_xs[3] + C4_W + 0.04, fb_x], [fb_start_y, fb_start_y], color=red, lw=1.15, zorder=1)
    ax.plot([fb_x, fb_x], [fb_start_y, fb_end_y], color=red, lw=1.15, zorder=1)
    ax.add_patch(FancyArrowPatch((fb_x, fb_end_y), (src_qif_x + SRC_W + 0.04, fb_end_y), arrowstyle="-|>", mutation_scale=8, color=red, lw=1.15, zorder=1))
    ax.text(11.68, 9.2, "manufacturing-oriented tolerancing", rotation=90, rotation_mode="anchor", ha="center", va="center", color=red, fontsize=5.7, weight="bold")

    fwd_x = 0.44
    ax.add_patch(FancyArrowPatch((fwd_x, SRC_Y - 0.15), (fwd_x, C4_Y + C4_H + 0.15), arrowstyle="-|>", mutation_scale=8, color=blue, lw=1.15, zorder=1))
    ax.text(0.22, 9.2, "tolerance-oriented manufacturing", rotation=90, rotation_mode="anchor", ha="center", va="center", color=blue, fontsize=5.7, weight="bold")

    ax.text(
        6.0,
        0.78,
        "Evidence boundary: AP242 and QIF MBD carry nominal design/quality semantics; without QIF measurement Results, "
        "the mapped mesh and SMS are predictive evidence, not measured validation.",
        ha="center",
        fontsize=5.3,
        color=muted,
    )
    outputs = _save(fig, output_dir / "integrated_technical_route")
    contract = {
        "core_conclusion": (
            "Traceable AP242/QIF semantics are fused and gated, projected to solver triangles, grounded by "
            "hybrid KG/RAG retrieval, compiled into a resource-aware CAPP and an auditable operation-wise "
            "machine/tool/setup error program, propagated as systematic plus stochastic SMS fields, and "
            "closed through GPS virtual metrology without modifying the design tolerances."
        ),
        "archetype": "schematic-led composite (vertical evidence pipeline with closed-loop feedback)",
        "backend": "Python/matplotlib",
        "target": "CAD/CIRP-style manufacturing manuscript main figure",
        "final_width_in": 7.2,
        "hero_element": "traceable CAPP-to-error-program-to-sequential-SMS chain with explicit GPS resimulation closure",
        "evidence_boundary": "nominal MBD semantics; no QIF measurement Results",
        "reviewer_risks": [
            "solver mesh and CAD proxy cases must remain distinguishable",
            "LLM output is bounded and audited; it is not numerical ground truth",
            "SMS and virtual metrology are predictive until measured surface validation is added",
            "geometry-inferred opposite companion planes require process-engineer confirmation",
            "high-contrast magnitude colouring is display-only; signed physical deviations remain authoritative",
        ],
    }
    (output_dir / "integrated_technical_route_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return outputs


def generate_benchmark_figure(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = [item["case_id"] for item in rows]
    x = np.arange(len(cases))
    width = 7.2 if len(cases) <= 6 else min(12.0, 1.15 * len(cases))
    fig = plt.figure(figsize=(width, 6.1))
    grid = fig.add_gridspec(3, 2, wspace=0.35, hspace=0.48)

    ax = fig.add_subplot(grid[0, 0])
    ax.bar(x - 0.18, [item["ap242_face_count"] for item in rows], 0.36, color=PALETTE["blue"], label="AP242")
    ax.bar(x + 0.18, [item["qif_face_count"] for item in rows], 0.36, color=PALETTE["teal"], label="QIF")
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylabel("Faces")
    ax.legend(ncol=2)
    _panel(ax, "a", "Topology varies across paired standards")

    ax = fig.add_subplot(grid[0, 1])
    exact = np.asarray([item["exact_or_equivalent_coverage"] for item in rows])
    mapped = np.asarray([item["ap242_primary_mapping_coverage"] for item in rows])
    ax.bar(x, exact, color=PALETTE["blue"], label="Exact/equivalent")
    ax.bar(x, np.maximum(mapped - exact, 0), bottom=exact, color=PALETTE["gold"], label="Partial/ambiguous")
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AP242 face fraction")
    ax.legend()
    _panel(ax, "b", "Cross-standard face association")

    ax = fig.add_subplot(grid[1, 0])
    ax.plot(x, [item["qif_feature_count"] for item in rows], marker="o", color=PALETTE["teal"], label="QIF features")
    ax.plot(x, [item["qif_characteristic_count"] for item in rows], marker="s", color=PALETTE["blue2"], label="QIF characteristics")
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylabel("Count")
    ax.legend()
    _panel(ax, "c", "Quality-semantic evidence")

    ax = fig.add_subplot(grid[1, 1])
    ax.bar(x, [item["operation_count"] for item in rows], color=PALETTE["blue2"])
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylabel("CAPP operations")
    _panel(ax, "d", "Validated route complexity")

    ax = fig.add_subplot(grid[2, 0])
    ax.bar(x, [item["max_tolerance_utilization"] for item in rows], color=PALETTE["green"])
    ax.axhline(1.0, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylabel("Max tolerance utilization")
    _panel(ax, "e", "Predictive tolerance-risk screen")

    ax = fig.add_subplot(grid[2, 1])
    ax.bar(x, [item["runtime_seconds"] for item in rows], color=PALETTE["dark"])
    ax.set_xticks(x, cases, rotation=25, rotation_mode="anchor", ha="right")
    ax.set_ylabel("Runtime (s)")
    _panel(ax, "f", "End-to-end runtime")
    fig.suptitle(
        f"{len(cases)}-case NIST AP242–QIF manufacturing reasoning benchmark",
        y=0.995,
        weight="bold",
        size=10,
    )
    fig.subplots_adjust(top=0.94)
    summary = _save(fig, output_dir / "five_case_benchmark")
    workflow = generate_workflow_figure(output_dir)
    return {"benchmark": summary, "workflow": workflow}
