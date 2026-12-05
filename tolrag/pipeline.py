from __future__ import annotations

import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

from .aagnet import AAGNetAdapter
from .ap242_parser import parse_ap242
from .config import (
    OUTPUT_ROOT,
    PROJECT_ROOT,
    PROJECT_VERSION,
    SAMPLE_ROOT,
    SMS_CLOSED_LOOP_MAX_ITERATIONS,
    SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
    ensure_project_dirs,
)
from .knowledge import KnowledgeStore
from .llm import LLMService
from .manufacturing_error import (
    build_manufacturing_error_program,
    revise_program_from_tolerance_feedback,
)
from .planning import CAPPPlanner
from .schemas import dump_json
from .semantic_mapping import build_manufacturing_mbd
from .skin import generate_skin_model
from .sms_calibration import cross_check_virtual_metrology
from .sms_reasoning import build_sms_program
from .step_geometry import build_step_face_bridge, describe_step_faces
from .validation import validate_capp
from .tolerance_feedback import assess_sms_tolerance_closure, evaluate_tolerance_feedback
from .virtual_metrology import simulate_virtual_metrology


ProgressCallback = Callable[[float, str], None]


class AP242ManufacturingPipeline:
    """Ten-stage AP242→AAGNet→KG/RAG→CAPP→SMS research pipeline."""

    def __init__(self, provider: str | None = None, aagnet_device: str = "auto") -> None:
        ensure_project_dirs()
        self.aagnet = AAGNetAdapter(device=aagnet_device)
        self.knowledge = KnowledgeStore()
        self.planner = CAPPPlanner(self.knowledge)
        self.llm = LLMService(self.knowledge, provider=provider)
        self.last_result: dict[str, Any] | None = None

    @property
    def status(self) -> dict[str, Any]:
        sample = SAMPLE_ROOT / "nist_ctc_01_asme1_ap242-e1.stp"
        return {
            "ap242_parser": {
                "ready": True,
                "mode": "Part21 semantic reference graph + OCC Face bridge",
            },
            "ap242_sample": {"ready": sample.is_file(), "path": str(sample)},
            "aagnet": self.aagnet.status,
            "llm": self.llm.status,
            "knowledge_documents": len(self.knowledge.documents),
            "kg_triples": len(self.knowledge.triples),
        }

    @staticmethod
    def _notify(callback: ProgressCallback | None, ratio: float, message: str) -> None:
        if callback:
            callback(ratio, message)

    def run(
        self,
        step_path: Path | str,
        material_hint: str = "",
        user_note: str = "",
        progress: ProgressCallback | None = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        source = Path(step_path)
        if not source.is_file():
            raise FileNotFoundError(f"AP242 文件不存在：{source}")
        if source.suffix.lower() not in {".step", ".stp", ".p21"}:
            raise ValueError("请输入 STEP AP242 文件（.step/.stp/.p21）")

        job_dir = OUTPUT_ROOT / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=False)
        step_copy = job_dir / f"source_ap242{source.suffix.lower()}"
        shutil.copy2(source, step_copy)
        stages: list[dict[str, Any]] = []

        def stage(number: int, ratio: float, name: str, function):
            self._notify(progress, ratio, f"阶段 {number}/10 · {name}")
            started = time.perf_counter()
            try:
                value = function()
            except Exception as exc:
                stages.append(
                    {
                        "stage": number,
                        "name": name,
                        "status": "failed",
                        "seconds": round(time.perf_counter() - started, 4),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise
            stages.append(
                {
                    "stage": number,
                    "name": name,
                    "status": "completed",
                    "seconds": round(time.perf_counter() - started, 4),
                }
            )
            return value

        face_bridge = stage(
            1,
            0.04,
            "AP242 输入、Schema 与 STEP Entity/Face 审计",
            lambda: build_step_face_bridge(step_copy),
        )
        parsed = stage(
            2,
            0.13,
            "解析几何、尺寸/GD&T、Datum 与语义引用图",
            lambda: parse_ap242(step_copy, face_bridge),
        )
        if material_hint.strip():
            parsed["product"]["material"] = material_hint.strip()
        descriptors = describe_step_faces(step_copy)
        aagnet = stage(
            3,
            0.29,
            "AAGNet 原始几何片段、概率与亲和度证据",
            lambda: self.aagnet.analyze(step_copy, job_dir),
        )
        mbd = stage(
            4,
            0.43,
            "AF→整体 MF 聚合、几何硬门控与 PMI/Datum 对应图",
            lambda: build_manufacturing_mbd(
                step_copy, parsed, aagnet, descriptors, job_dir
            ),
        )

        # Stages 5-9 are kept explicit in the manifest even though the planner
        # performs them in one deterministic pass over the same evidence.
        self._notify(progress, 0.55, "阶段 5/10 · KG/RAG 检索制造上下文")
        planner_started = time.perf_counter()
        capp = self.planner.plan(
            mbd, user_note=user_note, material_hint=material_hint
        )
        planner_seconds = time.perf_counter() - planner_started
        for number, name in (
            (5, "KG/RAG 检索制造上下文"),
            (6, "生成候选加工方法"),
            (7, "Datum 驱动 Setup 与工艺基准规划"),
            (8, "Operation 前置约束与顺序规划"),
            (9, "机床、刀具、夹具和参数证据匹配"),
        ):
            stages.append(
                {
                    "stage": number,
                    "name": name,
                    "status": "completed",
                    "seconds": round(planner_seconds / 5.0, 4),
                }
            )
        dump_json(job_dir / "capp_plan.json", capp)
        (job_dir / "capp_plan.md").write_text(capp["markdown"], encoding="utf-8")

        constraint_audit = stage(
            10,
            0.74,
            "约束验证与结构化 CAPP 审计",
            lambda: validate_capp(mbd, capp),
        )
        capp["constraint_audit"] = constraint_audit
        dump_json(job_dir / "constraint_audit.json", constraint_audit)
        dump_json(job_dir / "capp_plan.json", capp)

        self._notify(progress, 0.82, "大语言模型审查 Setup、路线、风险和检测闭环")
        llm_review = (
            self.llm.enhance_capp(capp, mbd)
            if use_llm
            else {"used": False, "status": self.llm.status, "analysis": capp["markdown"]}
        )
        (job_dir / "llm_capp_reasoning.md").write_text(
            llm_review["analysis"], encoding="utf-8"
        )

        self._notify(progress, 0.88, "编译机床/刀具/Setup误差程序并逐工序生成SMS")
        sms_program = build_sms_program(mbd, capp, self.llm, use_llm=use_llm)
        manufacturing_error_program = build_manufacturing_error_program(
            mbd, capp, sms_program
        )
        dump_json(job_dir / "sms_program.json", sms_program)
        dump_json(
            job_dir / "manufacturing_error_program.json", manufacturing_error_program
        )
        skin = generate_skin_model(
            step_copy, mbd, capp, job_dir, sms_program=sms_program
        )
        virtual_metrology = simulate_virtual_metrology(mbd, skin, job_dir)
        tolerance_feedback = evaluate_tolerance_feedback(
            mbd, skin, job_dir, virtual_metrology=virtual_metrology
        )
        closure_history = []
        revisions = []
        decision = assess_sms_tolerance_closure(
            virtual_metrology,
            tolerance_feedback,
            target_conformance=SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
        )
        closure_history.append(
            {
                "iteration": 0,
                "decision": decision,
                "virtual_metrology_summary": virtual_metrology.get("summary", {}),
            }
        )
        for iteration in range(1, SMS_CLOSED_LOOP_MAX_ITERATIONS + 1):
            if not decision.get("resimulation_required"):
                break
            sms_program, revision = revise_program_from_tolerance_feedback(
                sms_program, capp, tolerance_feedback, iteration
            )
            revisions.append(revision)
            dump_json(job_dir / "sms_program.json", sms_program)
            skin = generate_skin_model(
                step_copy, mbd, capp, job_dir, sms_program=sms_program
            )
            virtual_metrology = simulate_virtual_metrology(mbd, skin, job_dir)
            tolerance_feedback = evaluate_tolerance_feedback(
                mbd, skin, job_dir, virtual_metrology=virtual_metrology
            )
            decision = assess_sms_tolerance_closure(
                virtual_metrology,
                tolerance_feedback,
                target_conformance=SMS_CLOSED_LOOP_TARGET_CONFORMANCE,
            )
            closure_history.append(
                {
                    "iteration": iteration,
                    "decision": decision,
                    "revision": revision,
                    "virtual_metrology_summary": virtual_metrology.get("summary", {}),
                }
            )
        selfcheck = cross_check_virtual_metrology(sms_program, virtual_metrology)
        dump_json(job_dir / "sms_selfconsistency.json", selfcheck)
        closure = {
            "schema": "BIT-SMS-Tolerance-Closure/1.0",
            "status": (
                "iteration_limit_reached_requires_process_engineer"
                if decision.get("resimulation_required")
                else decision.get("status")
            ),
            "iterations_executed": len(closure_history),
            "history": closure_history,
            "capp_revisions": revisions,
            "design_tolerances_modified": False,
            "final_decision": decision,
        }
        dump_json(job_dir / "sms_tolerance_closure.json", closure)
        result = {
            "project_version": PROJECT_VERSION,
            "job_id": job_dir.name,
            "job_dir": str(job_dir),
            "mbd": mbd,
            "aagnet": aagnet,
            "capp": capp,
            "constraint_audit": constraint_audit,
            "llm_review": llm_review,
            "sms_program": sms_program,
            "manufacturing_error_program": manufacturing_error_program,
            "skin": skin,
            "virtual_metrology": virtual_metrology,
            "tolerance_feedback": tolerance_feedback,
            "sms_tolerance_closure": closure,
            "stage_trace": stages,
            "system_status": self.status,
        }
        dump_json(
            job_dir / "run_manifest.json",
            {
                "project_version": PROJECT_VERSION,
                "job_id": result["job_id"],
                "research_route": [item["name"] for item in stages]
                + ["LLM CAPP reasoning", "manufacturing-driven Skin Model Shape"],
                "stage_trace": stages,
                "correspondence_audit": mbd["correspondence_audit"],
                "constraint_audit_status": constraint_audit["status"],
                "system_status": result["system_status"],
                "artifacts": {
                    "source_ap242": step_copy.name,
                    "aagnet": "aagnet_features.json",
                    "semantic_mbd": "ap242_mbd_semantics.json",
                    "product_graph": "product_manufacturing_graph.json",
                    "feature_consolidation": "feature_consolidation_audit.json",
                    "visual_mbd": "ap242_mbd_pmi.glb",
                    "capp": "capp_plan.json",
                    "constraint_audit": "constraint_audit.json",
                    "llm_reasoning": "llm_capp_reasoning.md",
                    "skin": "skin_model_shape.json",
                    "sms_program": "sms_program.json",
                    "manufacturing_error_program": "manufacturing_error_program.json",
                    "virtual_metrology": "virtual_metrology.json",
                    "tolerance_feedback": "tolerance_feedback.json",
                    "sms_tolerance_closure": "sms_tolerance_closure.json",
                    "project_update_log": "project_update_log.txt",
                },
            },
        )
        update_log = PROJECT_ROOT / "PROJECT_UPDATE_LOG.txt"
        if update_log.is_file():
            shutil.copy2(update_log, job_dir / "project_update_log.txt")
        package_path = job_dir / "ap242_tolrag_research_package.zip"
        with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for artifact in job_dir.iterdir():
                if artifact.is_file() and artifact != package_path:
                    archive.write(artifact, arcname=artifact.name)
        result["package_path"] = str(package_path)
        self.last_result = result
        self._notify(progress, 1.0, "AP242 → AAGNet → CAPP → Skin Model Shape 完成")
        return result

    def chat(self, question: str) -> dict[str, Any]:
        return self.llm.answer(
            question,
            mbd=(self.last_result or {}).get("mbd"),
            capp=(self.last_result or {}).get("capp"),
        )
