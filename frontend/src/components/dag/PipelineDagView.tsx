import React, { useState } from 'react';
import { StudyResult } from '../../api/client';
import { Lang } from '../../i18n/translations';

interface Props {
  study: StudyResult;
  lang: Lang;
  onNextToCapp: () => void;
}

const LANE_GROUPS = [
  {
    id: 'lane1',
    titleEn: 'Phase I · Dual-Source Standard Ingestion & Analytic B-Rep Bridge',
    titleZh: '第一阶段 · 双源标准解析与解析 B-Rep 拓扑桥接',
    range: [1, 3],
    artifacts: ['run_manifest.json'],
  },
  {
    id: 'lane2',
    titleEn: 'Phase II · Neural AFR (AAGNet) & Cross-Standard Semantic Gates',
    titleZh: '第二阶段 · 神经特征识别 (AAGNet) 与跨标准语义一致性门控',
    range: [4, 9],
    artifacts: ['ap242_qif_crosswalk.json', 'ap242_qif_semantic_conflicts.json', 'unified_semantic_mesh.glb'],
  },
  {
    id: 'lane3',
    titleEn: 'Phase III · KG/RAG Retrieval & Constrained CAPP Materialization',
    titleZh: '第三阶段 · 知识图谱检索与受约束 CAPP 确定性物化审计',
    range: [10, 13],
    artifacts: ['capp_plan.json', 'unified_evidence_graph.json'],
  },
  {
    id: 'lane4',
    titleEn: 'Phase IV · CAPP-Conditioned Skin Model Shape (SMS) Synthesis',
    titleZh: '第四阶段 · 工艺条件化肤面模型 (SMS) 误差场数值合成',
    range: [14, 16],
    artifacts: ['manufacturing_error_program.json', 'sms_physical_surface.npz', 'skin_model_shape.glb'],
  },
  {
    id: 'lane5',
    titleEn: 'Phase V · Virtual CMM Metrology, Conformance Closure & Figures',
    titleZh: '第五阶段 · 虚拟三坐标测量、公差符合性评估与研究图版',
    range: [17, 25],
    artifacts: ['virtual_metrology.json', 'sms_tolerance_closure.json', 'integrated_research_package.zip'],
  },
];

export const PipelineDagView: React.FC<Props> = ({ study, lang, onNextToCapp }) => {
  const [selectedStage, setSelectedStage] = useState<number | null>(null);
  const stages = study.stage_trace || [];
  const totalSeconds = stages.reduce((acc, s) => acc + (s.seconds || 0), 0);
  const selectedObj = stages.find((s) => s.stage === selectedStage) || stages[0];

  return (
    <div className="panel">
      <div className="panel-head">
        <div>
          <p className="eyebrow">
            {lang === 'zh' ? '步骤 02 · 数字线程执行流水线与语义门控' : 'STAGE 02 · EXECUTION TRACE & CROSS-STANDARD GATES'}
          </p>
          <h2 className="serif-h2">
            {lang === 'zh'
              ? `21 阶段执行有向无环图 (DAG) — ${study.case_id}`
              : `21-Stage Digital Thread Execution DAG — ${study.case_id}`}
          </h2>
          <p className="panel-desc">
            {lang === 'zh'
              ? '按“几何解析 → 跨标准门控 → CAPP 工艺生成 → SMS 肤面合成 → 虚拟测量”顺序展示各阶段耗时、状态及可下载中间产物。'
              : 'Inspect per-stage execution timing, cross-standard audit status, and downloadable intermediate artifacts along the digital thread.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
          <span className="tag tag-info">
            {stages.length} {lang === 'zh' ? '阶段 · 总耗时' : 'Stages · Runtime'} {totalSeconds.toFixed(2)} s
          </span>
          <button className="btn btn-primary btn-sm" onClick={onNextToCapp}>
            {lang === 'zh' ? '下一步：检视与编辑 CAPP →' : 'Next: CAPP & HITL Editor →'}
          </button>
        </div>
      </div>

      {/* Cross-Standard Gate Summary Strip */}
      <div className="grid-4" style={{ marginBottom: '18px' }}>
        <div className="metric-box">
          <div className="metric-label">Geometry Identity Gate</div>
          <div className="metric-value">{String(study.identity?.status || 'audited').toUpperCase()}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Exact / Equiv. Face Coverage</div>
          <div className="metric-value">
            {study.association?.exact_or_equivalent_coverage !== undefined
              ? `${(Number(study.association.exact_or_equivalent_coverage) * 100).toFixed(1)}%`
              : '—'}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Blocking Semantic Conflicts</div>
          <div className="metric-value">{study.conflicts?.summary?.blocking_conflict_count ?? 0}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">CAPP Constraint Audit</div>
          <div className="metric-value">{String(study.capp_audit || 'checked').toUpperCase()}</div>
        </div>
      </div>

      {LANE_GROUPS.map((lane) => {
        const laneStages = stages.filter((s) => s.stage >= lane.range[0] && s.stage <= lane.range[1]);
        if (!laneStages.length) return null;
        const laneTime = laneStages.reduce((a, b) => a + (b.seconds || 0), 0);
        return (
          <div key={lane.id} className="dag-lane">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
              <strong style={{ fontSize: '13px', color: 'var(--ink)' }}>
                {lang === 'zh' ? lane.titleZh : lane.titleEn}
              </strong>
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', alignItems: 'center' }}>
                <span className="tag">{laneTime.toFixed(2)} s</span>
                {lane.artifacts
                  .filter((a) => study.assets.includes(a))
                  .map((art) => (
                    <a
                      key={art}
                      href={`/api/results/${encodeURIComponent(study.id)}/assets/${encodeURIComponent(art)}`}
                      target="_blank"
                      rel="noreferrer"
                      className="btn btn-sm"
                    >
                      {art}
                    </a>
                  ))}
              </div>
            </div>

            <div className="dag-nodes">
              {laneStages.map((st) => (
                <div
                  key={st.stage}
                  className={`dag-node ${selectedObj?.stage === st.stage ? 'selected' : ''} ${st.status === 'skipped' ? 'skipped' : ''} ${st.status === 'failed' ? 'failed' : ''}`}
                  onClick={() => setSelectedStage(st.stage)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--muted)' }} className="mono">
                    <span>STAGE {String(st.stage).padStart(2, '0')}</span>
                    <span>{(st.seconds || 0).toFixed(3)} s</span>
                  </div>
                  <div style={{ fontSize: '12.5px', fontWeight: 500, marginTop: '4px', color: 'var(--ink)' }}>
                    {st.name}
                  </div>
                  <div style={{ marginTop: '7px' }}>
                    <span
                      className={`tag ${
                        st.status === 'completed' ? 'tag-pass' : st.status === 'failed' ? 'tag-fail' : 'tag-warn'
                      }`}
                    >
                      {st.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        );
      })}

      {selectedObj && (
        <div className="callout" style={{ marginTop: '12px', marginBottom: 0 }}>
          <strong>
            Stage {String(selectedObj.stage).padStart(2, '0')} · {selectedObj.name}
          </strong>{' '}
          — Status: <span className="mono">{selectedObj.status}</span> · Runtime: <span className="mono">{selectedObj.seconds} s</span>
          {selectedObj.reason ? ` · Note: ${selectedObj.reason}` : ''}
          {selectedObj.error ? ` · Error: ${selectedObj.error}` : ''}
        </div>
      )}
    </div>
  );
};
