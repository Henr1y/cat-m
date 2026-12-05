"""Compare two CAT-M runs on the same CTC-01 pair and render the decoded region."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tolrag.step_geometry import mesh_step_faces


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf8"))


def snapshot(root, faces):
    neural = read(root, "aagnet_features.json")
    semantic = read(root, "unified_semantic_evidence.json")
    plan = read(root, "capp_plan.json")
    crosswalk = read(root, "ap242_qif_crosswalk.json")
    region = next(x for x in semantic["machining_features"] if set(x["face_ids"]) == set(faces))
    return {
        "input_sha256": {k: hashlib.sha256((root / k).read_bytes()).hexdigest()
                         for k in ("source_ap242.stp", "source_qif.qif")},
        "part_identity": crosswalk["identity_audit"]["status"],
        "num_faces": neural["summary"]["num_faces"],
        "decoder": neural["model_evidence"].get("decoder"),
        "recognition": plan["feature_recognition"],
        "raw_groups": [x["face_ids"] for x in neural["instances"] if set(x["face_ids"]) & set(faces)],
        "feature": {k: region[k] for k in ("feature_id", "feature_type", "face_step_entity_map",
                                           "face_roles", "planning_eligible")},
        "feature_operations": [op["operation_no"] for op in plan["operations"]
                               if op.get("feature_id") == region["feature_id"]],
        "qif_gate_counts": semantic["qif_metrology_gating"]["gate_status_counts"],
    }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "improved", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    faces = (77, 78, 79, 80)
    before = snapshot(args.baseline, faces)
    after = snapshot(args.improved, faces)
    if before["input_sha256"] != after["input_sha256"] or after["part_identity"] != "passed":
        raise ValueError("Expected two identity-matched runs on the same input pair")
    _, meshes = mesh_step_faces(args.improved / "source_ap242.stp")
    fig = plt.figure(figsize=(8,3.5), layout="constrained")
    vertices = np.concatenate([meshes[f].vertices for f in faces])
    lo, hi = vertices.min(0), vertices.max(0)
    for i, (title, groups) in enumerate([("Original AAGNet", before["raw_groups"]),
                                          ("AAGNet with GRC-ID", after["raw_groups"])]):
        ax = fig.add_subplot(1, 2, i+1, projection="3d", proj_type="ortho")
        for g, members in enumerate(groups):
            color = ("#317194", "#dd913f")[g % 2]
            for face in members:
                mesh = meshes[face]
                ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolor=color,
                                                     alpha=0.7, edgecolor="#e5edf0", linewidth=0.25))
        ax.set(xlim=(lo[0],hi[0]), ylim=(lo[1],hi[1]), zlim=(lo[2],hi[2]))
        ax.set_box_aspect(hi-lo)
        ax.view_init(26,-65)
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
        caption = " / ".join(", ".join(f"F{f}" for f in g) for g in groups)
        ax.text2D(.5, .02, caption, ha="center", transform=ax.transAxes, fontsize=10)
    fig.suptitle("CTC-01  |  Instance membership before downstream checks", fontsize=14)
    args.output.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output / "ctc01_instances.png", dpi=180)
    plt.close(fig)
    (args.output / "ctc01.json").write_text(json.dumps({"baseline": before, "improved": after},
                                                       indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
