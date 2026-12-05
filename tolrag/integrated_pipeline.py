from __future__ import annotations

import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

from .aagnet import AAGNetAdapter
from .contracts import validate_pair, enforce_semantic_gate, unified_evidence_graph
from .ap242_parser import parse_ap242
from .capp_construction import construct_capp_with_llm
from .config import (
    OUTPUT_ROOT,
    PROJECT_ROOT,
    PROJECT_VERSION,
    SMS_CLOSED_LOOP_MAX_ITERATIONS,
    SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
    ensure_project_dirs,
)
from .cross_standard import (
    associate_ap242_qif,
    build_ap242_only_crosswalk,
    fuse_ap242_only_semantics,
    fuse_qif_semantics,
)
from .evidence_cards import build_evidence_cards
from .external_toolchain import ExternalToolchain
from .input_modes import (
    INPUT_MODE_AP242_ONLY,
    INPUT_MODE_PAIRED,
    empty_qif_mbd,
    mode_contract,
)
from .knowledge import KnowledgeStore
from .llm import LLMService
from .manufacturing_error import (
    build_manufacturing_error_program,
    revise_program_from_tolerance_feedback,
)
from .planning import CAPPPlanner
from .publication_figures import generate_case_figures
from .qif_geometry import build_qif_geometry
from .qif_parser import parse_qif
from .schemas import dump_json
from .semantic_mapping import build_manufacturing_mbd
from .skin import generate_skin_model
from .sms_calibration import cross_check_virtual_metrology
from .qif_feature_gating import apply_qif_metrology_gate, record_gate_not_applicable
from .solver_mesh import build_solver_semantic_mesh, discover_solver_assets
from .sms_reasoning import build_sms_program
from .step_geometry import build_step_face_bridge, describe_step_faces
from .tolerance_feedback import (
    assess_sms_tolerance_closure,
    evaluate_tolerance_feedback,
)
from .validation import validate_capp
from .virtual_metrology import simulate_virtual_metrology


ProgressCallback = Callable[[float, str], None]


class IntegratedManufacturingPipeline:
    """AP242 (+ optional QIF) -> semantic mesh -> CAPP -> predictive SMS -> tolerance feedback."""

    STAGE_COUNT = 21

    def __init__(self, provider: str | None = None, aagnet_device: str = "auto") -> None:
        ensure_project_dirs()
        self.aagnet = AAGNetAdapter(device=aagnet_device)
        self.knowledge = KnowledgeStore()
        self.planner = CAPPPlanner(self.knowledge)
        self.llm = LLMService(self.knowledge, provider=provider)
        self.external_toolchain = ExternalToolchain()
        self.last_result: dict[str, Any] | None = None

    @property
    def status(self) -> dict[str, Any]:
        return {
            "project_version": PROJECT_VERSION,
            "ap242": "Part21 semantic graph + OpenCASCADE B-Rep bridge",
            "qif": "QIF 3.x MBD semantic parser + trimmed parametric tessellation",
            "aagnet": self.aagnet.status,
            "llm": self.llm.status,
            "external_toolchain": self.external_toolchain.status,
            "knowledge_documents": len(self.knowledge.documents),
            "kg_triples": len(self.knowledge.triples),
            "retrieval": self.knowledge.status,
        }

    @staticmethod
    def _notify(callback: ProgressCallback | None, ratio: float, message: str) -> None:
        if callback:
            callback(ratio, message)

    def run(
        self,
        step_path: Path | str,
        qif_path: Path | str | None = None,
        *,
        case_id: str = "",
        material_hint: str = "",
        user_note: str = "",
        output_dir: Path | str | None = None,
        progress: ProgressCallback | None = None,
        use_llm: bool = True,
        generate_figures: bool = True,
        solver_mesh_dat: Path | str | None = None,
        solver_triangle_face_mapping: Path | str | None = None,
        run_external_toolchain: bool = False,
        ablation: str | None = None,
        strict_pair: bool = False,
        error_model: str = 'sequential',
    ) -> dict[str, Any]:
        if error_model not in {'sequential', 'final_surface'}:
            raise ValueError('Unsupported error model')
        pair_contract = validate_pair(Path(step_path), Path(qif_path) if qif_path else None) if strict_pair else None
        if ablation not in {None, "no_aagnet"}:
            raise ValueError("ablation must be None or 'no_aagnet'")
        step_source = Path(step_path)
        qif_provided = qif_path is not None and str(qif_path).strip() not in {"", "None"}
        qif_source = Path(qif_path) if qif_provided else None
        input_mode = INPUT_MODE_PAIRED if qif_provided else INPUT_MODE_AP242_ONLY
        if not step_source.is_file():
            raise FileNotFoundError(f"AP242 file does not exist: {step_source}")
        if qif_provided and qif_source is not None and not qif_source.is_file():
            raise FileNotFoundError(f"QIF file does not exist: {qif_source}")
        if step_source.suffix.lower() not in {".step", ".stp", ".p21"}:
            raise ValueError("AP242 input must be .step/.stp/.p21")
        if qif_provided and qif_source is not None and qif_source.suffix.lower() not in {".qif", ".xml"}:
            raise ValueError("QIF input must be .qif/.xml")
        if input_mode == INPUT_MODE_AP242_ONLY and (
            solver_mesh_dat or solver_triangle_face_mapping or run_external_toolchain
        ):
            raise ValueError(
                "ANSYS triangle mapping is QIF-Face indexed. AP242-only mode cannot consume "
                "a solver DAT/mapping pair; provide the paired QIF to use the solver carrier."
            )

        job_dir = Path(output_dir) if output_dir is not None else OUTPUT_ROOT / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=False)
        step_copy = job_dir / f"source_ap242{step_source.suffix.lower()}"
        shutil.copy2(step_source, step_copy)
        qif_copy: Path | None = None
        if qif_source is not None:
            qif_copy = job_dir / f"source_qif{qif_source.suffix.lower()}"
            shutil.copy2(qif_source, qif_copy)
        stages: list[dict[str, Any]] = []
        if pair_contract:
            dump_json(job_dir / 'input_pair_contract.json', pair_contract)
        counter = 0

        def stage(name: str, function):
            nonlocal counter
            counter += 1
            ratio = min(counter / self.STAGE_COUNT, 0.98)
            self._notify(progress, ratio, f"Stage {counter}/{self.STAGE_COUNT}: {name}")
            started = time.perf_counter()
            try:
                value = function()
            except Exception as exc:
                stages.append(
                    {
                        "stage": counter,
                        "name": name,
                        "status": "failed",
                        "seconds": round(time.perf_counter() - started, 4),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                dump_json(job_dir / "failed_stage_trace.json", stages)
                raise
            stages.append(
                {
                    "stage": counter,
                    "name": name,
                    "status": "completed",
                    "seconds": round(time.perf_counter() - started, 4),
                }
            )
            return value

        def skip_stage(name: str, reason: str) -> None:
            nonlocal counter
            counter += 1
            ratio = min(counter / self.STAGE_COUNT, 0.98)
            self._notify(
                progress, ratio, f"Stage {counter}/{self.STAGE_COUNT}: {name} (skipped)"
            )
            stages.append(
                {
                    "stage": counter,
                    "name": name,
                    "status": "skipped",
                    "seconds": 0.0,
                    "reason": reason,
                }
            )

        def _descriptor_only_aagnet(face_descriptors, ablation_dir: Path) -> dict[str, Any]:
            """Evidence-chain ablation: neural AFR removed, analytic surfaces only.

            No feature instances are produced, so every PMI/Datum target face is
            handled by the deterministic AP242 semantic-surface fallback and CAPP
            reasons from PMI plus analytic geometry alone.
            """

            primitives = {"plane", "cylinder", "cone", "sphere", "torus"}
            record = {
                "schema": "BIT-AAGNet-Ablated/1.0",
                "ablation": "no_aagnet",
                "summary": {"num_faces": len(face_descriptors)},
                "instances": [],
                "surface_labels": [
                    item.surface_type if item.surface_type in primitives else "other"
                    for item in face_descriptors
                ],
                "edges": [],
                "model_evidence": {
                    "schema": "BIT-AAGNet-Raw-Evidence/1.0",
                    "evidence_level": "ablated_no_neural_inference",
                    "face_predictions": [],
                    "adjacent_face_affinities": [],
                },
                "runtime_device": "none",
                "runtime_device_reason": "no_aagnet ablation: neural AFR intentionally removed",
            }
            dump_json(ablation_dir / "aagnet_features.json", record)
            return record

        face_bridge = stage("AP242 schema, entity and Face bridge audit", lambda: build_step_face_bridge(step_copy))
        parsed_ap242 = stage("AP242 geometry, PMI and Datum semantic parsing", lambda: parse_ap242(step_copy, face_bridge))
        if material_hint.strip():
            parsed_ap242["product"]["material"] = material_hint.strip()
        descriptors = stage("AP242 analytic Face descriptors", lambda: describe_step_faces(step_copy))
        if ablation == "no_aagnet":
            aagnet = stage(
                "AAGNet atomic feature recognition",
                lambda: _descriptor_only_aagnet(descriptors, job_dir),
            )
        else:
            aagnet = stage(
                "AAGNet recognition with GRC-ID instance decoding",
                lambda: self.aagnet.analyze(step_copy, job_dir),
            )
        mbd = stage(
            "AF-to-MF consolidation and AP242 semantic join",
            lambda: build_manufacturing_mbd(step_copy, parsed_ap242, aagnet, descriptors, job_dir),
        )
        if input_mode == INPUT_MODE_PAIRED:
            qif_mbd = stage("QIF MBD Feature-Characteristic-Datum parsing", lambda: parse_qif(qif_copy))
            qif_geometry = stage(
                "QIF trimmed parametric geometry tessellation",
                lambda: build_qif_geometry(qif_copy, qif_mbd, job_dir),
            )
            crosswalk = stage(
                "AP242-QIF partition, candidate association and identity gate",
                lambda: associate_ap242_qif(
                    step_copy,
                    descriptors,
                    qif_mbd,
                    qif_geometry["mesh_cache_path"],
                    job_dir,
                ),
            )
        else:
            skip_stage(
                "QIF MBD Feature-Characteristic-Datum parsing",
                "AP242-only degraded mode: QIF was not provided",
            )
            skip_stage(
                "QIF trimmed parametric geometry tessellation",
                "AP242-only degraded mode: QIF was not provided",
            )
            qif_mbd = empty_qif_mbd()
            qif_geometry = {
                "status": "skipped",
                "reason": "qif_absent",
                "mesh_cache_path": None,
            }
            crosswalk = stage(
                "AP242-QIF partition, candidate association and identity gate",
                lambda: build_ap242_only_crosswalk(step_copy, descriptors, job_dir),
            )
        if strict_pair:
            enforce_semantic_gate({}, crosswalk)
        solver_case_dir = PROJECT_ROOT / "data" / "solver_mesh" / (case_id or step_source.stem)
        discovered_dat, discovered_mapping = discover_solver_assets(solver_case_dir)
        if input_mode == INPUT_MODE_AP242_ONLY:
            # QIF-Face indexed ANSYS maps must not leak into the degraded thread,
            # even when a same-id paired mesh already exists on disk (e.g. CTC-01).
            resolved_solver_mesh = None
            resolved_triangle_mapping = None
        else:
            resolved_solver_mesh = Path(solver_mesh_dat) if solver_mesh_dat else discovered_dat
            resolved_triangle_mapping = (
                Path(solver_triangle_face_mapping)
                if solver_triangle_face_mapping
                else discovered_mapping
            )

        def project_qif_to_solver_mesh() -> dict[str, Any]:
            external_execution: dict[str, Any] | None = None
            mesh_path = resolved_solver_mesh
            mapping_path = resolved_triangle_mapping
            explicit_pair = solver_mesh_dat is not None and solver_triangle_face_mapping is not None
            if input_mode == INPUT_MODE_PAIRED and run_external_toolchain and not explicit_pair:
                external_execution = self.external_toolchain.run(
                    step_path=step_copy,
                    qif_path=qif_copy,
                    output_dir=job_dir / "external_toolchain",
                    job_root=job_dir,
                    case_id=case_id or step_source.stem,
                )
                mesh_path = Path(external_execution["ansys_dat"])
                mapping_path = Path(external_execution["triangle_face_mapping"])
            summary = build_solver_semantic_mesh(
                case_id=case_id or step_source.stem,
                qif_mbd=qif_mbd,
                crosswalk=crosswalk,
                output_dir=job_dir,
                ansys_dat=mesh_path,
                triangle_face_mapping=mapping_path,
                ap242_mbd=mbd,
                input_mode=input_mode,
            )
            if external_execution is not None:
                summary["external_execution"] = external_execution
                dump_json(job_dir / "solver_mesh_mapping_summary.json", summary)
            return summary

        solver_mesh = stage(
            "QIF Feature/Characteristic/Datum projection to solver triangles",
            project_qif_to_solver_mesh,
        )
        mbd["solver_mesh_mapping"] = solver_mesh
        if input_mode == INPUT_MODE_PAIRED:

            def fuse_and_gate() -> dict[str, Any]:
                fused = fuse_qif_semantics(mbd, qif_mbd, crosswalk, job_dir)
                apply_qif_metrology_gate(fused, qif_mbd, crosswalk, descriptors, job_dir)
                # Re-dump so the on-disk snapshot reflects post-gate feature status.
                dump_json(job_dir / "unified_semantic_evidence.json", fused)
                return fused

            mbd = stage(
                "Unified semantic mesh and feature evidence packages",
                fuse_and_gate,
            )
        else:

            def fuse_degraded() -> dict[str, Any]:
                fused = fuse_ap242_only_semantics(mbd, crosswalk, job_dir)
                record_gate_not_applicable(fused, job_dir)
                return fused

            mbd = stage(
                "Unified semantic mesh and feature evidence packages",
                fuse_degraded,
            )

        if strict_pair:
            enforce_semantic_gate(mbd, crosswalk)
        candidates = stage(
            "KG/RAG-grounded bounded CAPP candidate generation",
            lambda: self.planner.plan_candidates(
                mbd, user_note=user_note, material_hint=material_hint
            ),
        )
        candidate_audits = stage(
            "Deterministic validation of all CAPP candidates",
            lambda: {
                item["candidate_id"]: validate_capp(mbd, item) for item in candidates
            },
        )
        for item in candidates:
            item["constraint_audit"] = candidate_audits[item["candidate_id"]]
        dump_json(job_dir / "capp_candidates.json", candidates)
        dump_json(job_dir / "capp_candidate_audits.json", candidate_audits)

        evidence_cards = build_evidence_cards(mbd)
        dump_json(job_dir / "feature_evidence_cards.json", evidence_cards)
        mbd["feature_evidence_cards"] = evidence_cards

        def construct_or_select() -> dict[str, Any]:
            if not use_llm:
                selected = next(
                    item for item in candidates if item["planning_strategy"] == "balanced"
                )
                return {
                    "plan": None,
                    "selection": {
                        "used": False,
                        "mode": "llm_explicitly_disabled",
                        "selected_candidate_id": selected["candidate_id"],
                        "reasoning": "LLM was disabled by the caller; deterministic balanced candidate selected.",
                        "evidence_ids": [],
                        "risks": ["No LLM inference was executed"],
                        "status": self.llm.status,
                    },
                }
            if self.llm.provider is None:
                return {"plan": None, "selection": self.llm.select_capp_candidate(candidates, mbd)}
            constructed, construction_record = construct_capp_with_llm(
                self.llm,
                self.planner,
                self.knowledge,
                mbd,
                candidates,
                user_note=user_note,
                material_hint=material_hint,
                cards=evidence_cards,
            )
            if constructed is not None:
                return {"plan": constructed, "selection": construction_record}
            fallback = self.llm.select_capp_candidate(candidates, mbd)
            fallback["construction_attempt"] = {
                key: value for key, value in construction_record.items() if key != "trace"
            }
            fallback["construction_trace"] = construction_record.get("trace", [])
            return {"plan": None, "selection": fallback}

        capp_decision = stage(
            "LLM tool-calling constrained CAPP construction with audited selection fallback",
            construct_or_select,
        )
        capp_selection = capp_decision["selection"]
        if capp_decision["plan"] is not None:
            capp = capp_decision["plan"]
        else:
            capp = next(
                item
                for item in candidates
                if item["candidate_id"] == capp_selection["selected_candidate_id"]
            )
        trace_events = capp_selection.pop("trace", None)
        if trace_events is None:
            trace_events = capp_selection.pop("construction_trace", [])
        construction_trace = {
            "mode": capp_selection.get("mode"),
            "tool_call_count": capp_selection.get("tool_call_count", 0),
            "trace": trace_events,
        }
        dump_json(job_dir / "capp_construction_trace.json", construction_trace)
        capp["llm_rag_selection"] = capp_selection
        constraint_audit = capp["constraint_audit"]
        dump_json(job_dir / "capp_plan.json", capp)
        dump_json(job_dir / 'unified_evidence_graph.json', unified_evidence_graph(mbd, capp))
        (job_dir / "capp_plan.md").write_text(capp["markdown"], encoding="utf-8")

        llm_review = stage(
            "LLM CAPP reasoning narrative and risk audit",
            lambda: (
                self.llm.enhance_capp(capp, mbd)
                if use_llm
                else {"used": False, "status": self.llm.status, "analysis": capp["markdown"]}
            ),
        )
        (job_dir / "llm_capp_reasoning.md").write_text(
            llm_review["analysis"], encoding="utf-8"
        )
        dump_json(job_dir / "llm_capp_review.json", llm_review)
        sms_program = stage(
            "LLM-guided bounded manufacturing-error mechanism program",
            lambda: build_sms_program(mbd, capp, self.llm, use_llm=use_llm and error_model != 'final_surface'),
        )
        manufacturing_error_program = stage(
            "CAPP-bound machine/tool/setup manufacturing-error program",
            lambda: build_manufacturing_error_program(mbd, capp, sms_program, model_mode=error_model),
        )
        dump_json(job_dir / "sms_program.json", sms_program)
        dump_json(job_dir / "manufacturing_error_program.json", manufacturing_error_program)
        dump_json(job_dir / 'unified_evidence_graph.json', unified_evidence_graph(mbd, capp, sms_program))
        skin = stage(
            "Numerical predictive Skin Model Shape generation",
            lambda: generate_skin_model(step_copy, mbd, capp, job_dir, sms_program=sms_program),
        )
        def run_virtual_metrology_with_selfcheck() -> dict[str, Any]:
            vm = simulate_virtual_metrology(mbd, skin, job_dir)
            selfcheck = cross_check_virtual_metrology(sms_program, vm)
            dump_json(job_dir / "sms_selfconsistency.json", selfcheck)
            vm["sms_selfconsistency"] = {
                key: value for key, value in selfcheck.items() if key != "checks"
            }
            return vm

        virtual_metrology = stage(
            "Virtual metrology: simulated inspection of the predicted SMS",
            run_virtual_metrology_with_selfcheck,
        )
        tolerance_feedback = stage(
            "Manufacturing-oriented tolerance risk and counterfactual feedback",
            lambda: evaluate_tolerance_feedback(
                mbd, skin, job_dir, virtual_metrology=virtual_metrology
            ),
        )

        def run_sms_tolerance_closure() -> dict[str, Any]:
            current_program = sms_program
            current_skin = skin
            current_vm = virtual_metrology
            current_feedback = tolerance_feedback
            history: list[dict[str, Any]] = []
            revisions: list[dict[str, Any]] = []

            def archive_iteration(index: int, decision: dict[str, Any]) -> None:
                iteration_dir = job_dir / "sms_iterations" / f"iteration_{index:02d}"
                iteration_dir.mkdir(parents=True, exist_ok=True)
                for name in (
                    "sms_program.json",
                    "skin_model_shape.json",
                    "skin_model_shape.glb",
                    "sms_physical_surface.npz",
                    "sms_deviation_heatmap.png",
                    "skin_surface_topography.png",
                    "virtual_metrology.json",
                    "virtual_metrology.csv",
                    "tolerance_feedback.json",
                    "tolerance_feedback.csv",
                    "sms_selfconsistency.json",
                ):
                    source = job_dir / name
                    if source.is_file():
                        shutil.copy2(source, iteration_dir / name)
                dump_json(iteration_dir / "closure_decision.json", decision)

            decision = assess_sms_tolerance_closure(
                current_vm,
                current_feedback,
                target_conformance=SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
            )
            history.append(
                {
                    "iteration": 0,
                    "decision": decision,
                    "virtual_metrology_summary": current_vm.get("summary", {}),
                    "tolerance_feedback_summary": current_feedback.get("summary", {}),
                }
            )
            archive_iteration(0, decision)

            maximum_iterations = 0 if error_model == 'final_surface' else SMS_CLOSED_LOOP_MAX_ITERATIONS
            for iteration in range(1, max(0, maximum_iterations) + 1):
                if not decision.get("resimulation_required"):
                    break
                current_program, revision = revise_program_from_tolerance_feedback(
                    current_program, capp, current_feedback, iteration
                )
                revisions.append(revision)
                dump_json(job_dir / "sms_program.json", current_program)
                current_skin = generate_skin_model(
                    step_copy, mbd, capp, job_dir, sms_program=current_program
                )
                current_vm = simulate_virtual_metrology(mbd, current_skin, job_dir)
                selfcheck = cross_check_virtual_metrology(current_program, current_vm)
                dump_json(job_dir / "sms_selfconsistency.json", selfcheck)
                current_vm["sms_selfconsistency"] = {
                    key: value for key, value in selfcheck.items() if key != "checks"
                }
                dump_json(job_dir / "virtual_metrology.json", current_vm)
                current_feedback = evaluate_tolerance_feedback(
                    mbd, current_skin, job_dir, virtual_metrology=current_vm
                )
                decision = assess_sms_tolerance_closure(
                    current_vm,
                    current_feedback,
                    target_conformance=SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
                )
                history.append(
                    {
                        "iteration": iteration,
                        "decision": decision,
                        "revision": revision,
                        "virtual_metrology_summary": current_vm.get("summary", {}),
                        "tolerance_feedback_summary": current_feedback.get("summary", {}),
                    }
                )
                archive_iteration(iteration, decision)

            final_status = str(decision.get("status"))
            if decision.get("resimulation_required"):
                final_status = ('assessment_requires_process_review' if error_model == 'final_surface'
                                else 'iteration_limit_reached_requires_process_engineer')
            report = {
                "schema": "BIT-SMS-Tolerance-Closure/1.0",
                "status": final_status,
                "target_conformance_rate": SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
                "maximum_resimulation_iterations": maximum_iterations,
                "error_model": error_model,
                "iterations_executed": len(history),
                "history": history,
                "capp_revisions": revisions,
                "design_tolerances_modified": False,
                "failed_iterations_retained_under": "sms_iterations/",
                "final_decision": decision,
                "scientific_boundary": (
                    "Counterfactual parameter/resource improvements are reduced-order research "
                    "hypotheses and require process-engineer approval, CAM/CAE and physical trials."
                ),
            }
            dump_json(job_dir / "sms_tolerance_closure.json", report)
            revised_capp = dict(capp)
            revised_capp["closed_loop_revision_history"] = revisions
            revised_capp["closed_loop_status"] = final_status
            dump_json(job_dir / "capp_closed_loop_plan.json", revised_capp)
            return {
                "report": report,
                "sms_program": current_program,
                "skin": current_skin,
                "virtual_metrology": current_vm,
                "tolerance_feedback": current_feedback,
            }

        closure_outcome = stage(
            "GPS tolerance conformance gate and CAPP/SMS resimulation closure",
            run_sms_tolerance_closure,
        )
        sms_tolerance_closure = closure_outcome["report"]
        sms_program = closure_outcome["sms_program"]
        skin = closure_outcome["skin"]
        virtual_metrology = closure_outcome["virtual_metrology"]
        tolerance_feedback = closure_outcome["tolerance_feedback"]
        manufacturing_error_program["closed_loop_revisions"] = sms_tolerance_closure.get(
            "capp_revisions", []
        )
        dump_json(job_dir / "manufacturing_error_program.json", manufacturing_error_program)

        result: dict[str, Any] = {
            "project_version": PROJECT_VERSION,
            "case_id": case_id or step_source.stem,
            "job_id": job_dir.name,
            "job_dir": str(job_dir),
            "input_mode": input_mode,
            "capability_mode": "full" if input_mode == INPUT_MODE_PAIRED else "degraded",
            "ablation": ablation,
            "mbd": mbd,
            "qif_mbd": qif_mbd,
            "qif_geometry": qif_geometry,
            "crosswalk": crosswalk,
            "solver_mesh": solver_mesh,
            "aagnet": aagnet,
            "capp_candidates": candidates,
            "capp_selection": capp_selection,
            "capp": capp,
            "constraint_audit": constraint_audit,
            "llm_review": llm_review,
            "sms_program": sms_program,
            "manufacturing_error_program": manufacturing_error_program,
            "skin": skin,
            "virtual_metrology": virtual_metrology,
            "tolerance_feedback": tolerance_feedback,
            "sms_tolerance_closure": sms_tolerance_closure,
            "stage_trace": stages,
            "system_status": self.status,
        }
        if generate_figures:
            figures = stage(
                "Publication-grade case figures and source-data contract",
                lambda: generate_case_figures(result, job_dir / "figures"),
            )
        else:
            counter += 1
            stages.append(
                {
                    "stage": counter,
                    "name": "Publication-grade case figures and source-data contract",
                    "status": "skipped",
                    "seconds": 0.0,
                }
            )
            figures = {}
        result["figures"] = figures

        manifest = {
            "schema": "BIT-Integrated-Manufacturing-Run/1.1",
            "cat_m": {"language": "en", "public_input_contract": 'dual_input' if strict_pair else 'research',
                      "error_model": error_model, "request_mode": 'llm' if use_llm else 'rules'},
            "project_version": PROJECT_VERSION,
            "case_id": result["case_id"],
            "job_id": result["job_id"],
            "input_mode": input_mode,
            "capability_mode": "full" if input_mode == INPUT_MODE_PAIRED else "degraded",
            "ablation": ablation,
            "mode_contract": mode_contract(input_mode),
            "authority_contract": {
                **mode_contract(input_mode)["authority_contract"],
                "solver_mesh_semantics": (
                    "nominal QIF semantics on surface triangles; not measured deviation"
                    if input_mode == INPUT_MODE_PAIRED
                    else "AP242 Face/PMI labels on a nominal CAD tessellation; QIF-indexed ANSYS carrier not used"
                ),
                "virtual_metrology": (
                    "simulated inspection of the predictive SMS; not physical measurement"
                ),
            },
            "llm_execution": {
                "capp_review_used": llm_review.get("used", False),
                "capp_selection": capp_selection.get("mode"),
                "capp_llm_used": capp_selection.get("used", False),
                "capp_tool_call_count": capp_selection.get("tool_call_count", 0),
                "capp_decision_space": (
                    "tool-calling constrained route construction"
                    if capp_selection.get("mode") == "llm_tool_constructed_capp"
                    else "bounded candidate selection"
                ),
                "sms_reasoning": sms_program.get("reasoning_source"),
                "sms_llm_used": sms_program.get("reasoning", {}).get("used", False),
            },
            "retrieval": self.knowledge.status,
            "identity_audit": crosswalk["identity_audit"],
            "semantic_conflict_summary": mbd.get(
                "ap242_qif_semantic_conflict_audit", {}
            ).get("summary", {}),
            "association_summary": {
                key: value
                for key, value in crosswalk["association"].items()
                if key not in {"primary", "secondary"}
            },
            "solver_mesh_mapping_summary": solver_mesh,
            "constraint_audit": constraint_audit,
            "virtual_metrology_summary": virtual_metrology.get("summary", {}),
            "tolerance_feedback_summary": tolerance_feedback["summary"],
            "sms_tolerance_closure": {
                "status": sms_tolerance_closure.get("status"),
                "iterations_executed": sms_tolerance_closure.get("iterations_executed"),
                "final_decision": sms_tolerance_closure.get("final_decision"),
            },
            "stage_trace": stages,
            "artifacts": {
                "source_ap242": step_copy.name,
                "source_qif": qif_copy.name if qif_copy is not None else None,
                "qif_geometry": "qif_mbd_model.glb",
                "crosswalk": "ap242_qif_crosswalk.json",
                "semantic_mesh": "unified_semantic_mesh.glb",
                "qif_face_partition_mesh": "qif_face_partition_mesh.glb",
                "pmi_datum_mapped_mesh": "pmi_datum_mapped_mesh.glb",
                "solver_semantic_mesh": "solver_semantic_mesh.npz",
                "pmi_to_solver_mesh": "pmi_to_solver_mesh.csv",
                "solver_mesh_mapping_summary": "solver_mesh_mapping_summary.json",
                "evidence_packages": "feature_evidence_packages.json",
                "semantic_conflicts": "ap242_qif_semantic_conflicts.json",
                "feature_evidence_cards": "feature_evidence_cards.json",
                "capp_candidates": "capp_candidates.json",
                "capp_construction_trace": "capp_construction_trace.json",
                "capp": "capp_plan.json",
                "capp_reasoning": "llm_capp_reasoning.md",
                "capp_review": "llm_capp_review.json",
                "sms_program": "sms_program.json",
                "manufacturing_error_program": "manufacturing_error_program.json",
                "skin": "skin_model_shape.json",
                "sms_physical_surface": "sms_physical_surface.npz",
                "virtual_metrology": "virtual_metrology.json",
                "virtual_metrology_table": "virtual_metrology.csv",
                "tolerance_feedback": "tolerance_feedback.json",
                "sms_tolerance_closure": "sms_tolerance_closure.json",
                "capp_closed_loop_plan": "capp_closed_loop_plan.json",
                "sms_iterations": "sms_iterations/",
                "figures": "figures/",
            },
        }
        dump_json(job_dir / "run_manifest.json", manifest)
        update_log = PROJECT_ROOT / "PROJECT_UPDATE_LOG.txt"
        if update_log.is_file():
            shutil.copy2(update_log, job_dir / "project_update_log.txt")
        package_path = job_dir / "integrated_research_package.zip"
        with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for artifact in job_dir.rglob("*"):
                if artifact.is_file() and artifact != package_path:
                    archive.write(artifact, arcname=artifact.relative_to(job_dir))
        result["package_path"] = str(package_path)
        self.last_result = result
        self._notify(
            progress,
            1.0,
            "AP242 + QIF -> CAPP -> SMS -> tolerance feedback completed"
            if input_mode == INPUT_MODE_PAIRED
            else "AP242-only degraded mode -> CAPP -> SMS -> tolerance feedback completed",
        )
        return result
