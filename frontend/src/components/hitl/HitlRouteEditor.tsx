import React, { useEffect, useState } from 'react';
import { api, StudyResult } from '../../api/client';
import { Lang, UI_TEXT } from '../../i18n/translations';

interface Props {
  study: StudyResult;
  catalog: { machines: any[]; tools: any[]; processes: any[] } | null;
  lang: Lang;
  onRevisionCreated: (newRunId: string, parentId: string) => void;
  onProceedToSms: (studyId: string) => void;
}

export const HitlRouteEditor: React.FC<Props> = ({
  study,
  catalog,
  lang,
  onRevisionCreated,
  onProceedToSms,
}) => {
  const t = UI_TEXT[lang];
  const [rows, setRows] = useState<any[]>([]);
  const [candidates, setCandidates] = useState<any[]>([]);
  const [note, setNote] = useState<string>('');
  const [includeStockPrior, setIncludeStockPrior] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const [lastOutcome, setLastOutcome] = useState<any>(null);

  useEffect(() => {
    setRows(
      study.operations.map((op) => ({
        original_operation_no: op.no,
        no: op.no,
        setup: op.setup,
        feature: op.feature,
        process: op.process,
        name: op.name,
        faces: op.faces,
        requirements: op.requirements,
        machine_id: op.machine_id || '',
        tool_id: op.tool_id || '',
        vc_m_per_min: String(op.parameters?.vc_m_per_min ?? '160'),
        fz_mm_per_tooth: String(op.parameters?.fz_mm_per_tooth ?? op.parameters?.feed_mm_per_rev ?? '0.06'),
        depth_of_cut_mm: String(op.parameters?.depth_of_cut_mm ?? op.parameters?.downfeed_mm_per_pass ?? '0.5'),
      }))
    );
    setLastOutcome(study.hitl_audit ? { hitl_audit: study.hitl_audit, new_run_id: study.id } : null);
    api.candidates(study.id).then(setCandidates).catch(() => setCandidates([]));
  }, [study.id]);

  const moveRow = (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= rows.length) return;
    const copy = [...rows];
    const [item] = copy.splice(idx, 1);
    copy.splice(target, 0, item);
    setRows(copy);
  };

  const updateField = (idx: number, key: string, val: string) => {
    const copy = [...rows];
    copy[idx] = { ...copy[idx], [key]: val };
    setRows(copy);
  };

  const loadPresetCandidate = (cand: any) => {
    setRows(
      cand.operations.map((op: any) => ({
        original_operation_no: op.no,
        no: op.no,
        setup: op.setup,
        feature: op.feature,
        process: op.process,
        name: op.name,
        faces: [],
        requirements: [],
        machine_id: op.machine_id || '',
        tool_id: op.tool_id || '',
        vc_m_per_min: String(op.parameters?.vc_m_per_min ?? '160'),
        fz_mm_per_tooth: String(op.parameters?.fz_mm_per_tooth ?? op.parameters?.feed_mm_per_rev ?? '0.06'),
        depth_of_cut_mm: String(op.parameters?.depth_of_cut_mm ?? '0.5'),
      }))
    );
  };

  const handleRecompute = async () => {
    setBusy(true);
    setError('');
    try {
      const payload = {
        engineer_note: note || 'Human-in-the-loop CAPP parameter and resource revision',
        include_stock_prior: includeStockPrior,
        operations: rows.map((r, i) => ({
          original_operation_no: r.original_operation_no,
          no: (i + 1) * 10,
          setup: r.setup,
          feature: r.feature,
          process: r.process,
          name: r.name,
          machine_id: r.machine_id,
          tool_id: r.tool_id,
          parameters: {
            vc_m_per_min: r.vc_m_per_min,
            fz_mm_per_tooth: r.fz_mm_per_tooth,
            depth_of_cut_mm: r.depth_of_cut_mm,
          },
        })),
      };
      const res = await api.hitlRecompute(study.id, payload);
      setLastOutcome(res);
    } catch (err: any) {
      setError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  const checks = study.constraint_audit_detail?.checks || [];

  return (
    <div>
      {/* CAPP Summary & Setup Overview */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <p className="eyebrow">{t.cappSectionEyebrow}</p>
            <h2 className="serif-h2">
              {t.cappTitle} — {study.case_id}
            </h2>
            <p className="panel-desc">{t.cappDesc}</p>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            <span className={`tag ${study.capp_audit === 'pass' ? 'tag-pass' : 'tag-warn'}`}>
              Audit: {String(study.capp_audit || 'checked').toUpperCase()}
            </span>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => onProceedToSms(lastOutcome?.new_run_id || study.id)}
            >
              {t.proceedToSms} →
            </button>
          </div>
        </div>

        <div className="grid-4" style={{ marginBottom: '16px' }}>
          <div className="metric-box">
            <div className="metric-label">Workpiece Material</div>
            <div className="metric-value" style={{ fontSize: '15px' }}>{study.material || 'Unspecified'}</div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Operations / Setups</div>
            <div className="metric-value">
              {study.economics?.operation_count ?? rows.length} ops / {study.economics?.setup_count ?? 1} setups
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Unique Cutting Tools</div>
            <div className="metric-value">{study.economics?.unique_tool_count ?? '—'}</div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Est. Cycle / Cost Index</div>
            <div className="metric-value">
              {study.economics
                ? `${study.economics.estimated_total_cycle_minutes} min · $${study.economics.estimated_batch_unit_cost_usd}`
                : '—'}
            </div>
          </div>
        </div>

        {checks.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '14px' }}>
            {checks.map((ck) => (
              <span
                key={ck.check_id}
                title={ck.message}
                className={`tag ${ck.status === 'pass' ? 'tag-pass' : ck.status === 'fail' ? 'tag-fail' : 'tag-warn'}`}
              >
                {ck.check_id}: {ck.status}
              </span>
            ))}
          </div>
        )}

        {candidates.length > 0 && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', marginBottom: '14px' }}>
            <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-soft)' }}>{t.loadPreset}</span>
            {candidates.map((c) => (
              <button key={c.candidate_id} className="btn btn-sm" onClick={() => loadPresetCandidate(c)}>
                {c.planning_strategy} ({c.operations.length} ops · ${c.economics?.estimated_batch_unit_cost_usd})
              </button>
            ))}
          </div>
        )}

        {/* Editable Booktabs CAPP Process Table */}
        <div className="table-wrap">
          <table className="academic-table">
            <thead>
              <tr>
                <th>Order</th>
                <th>Setup</th>
                <th>Feature</th>
                <th>Process Type</th>
                <th>Machine Resource</th>
                <th>Cutting Tool</th>
                <th>vc (m/min)</th>
                <th>fz (mm/t)</th>
                <th>ap (mm)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => (
                <tr key={`${r.original_operation_no}-${idx}`}>
                  <td style={{ whiteSpace: 'nowrap' }}>
                    <button className="btn btn-sm" disabled={idx === 0} onClick={() => moveRow(idx, -1)} aria-label="Move Up">
                      Up
                    </button>{' '}
                    <button
                      className="btn btn-sm"
                      disabled={idx === rows.length - 1}
                      onClick={() => moveRow(idx, 1)}
                      aria-label="Move Down"
                    >
                      Dn
                    </button>{' '}
                    <span className="mono" style={{ marginLeft: '4px', fontWeight: 600 }}>
                      OP-{(idx + 1) * 10}
                    </span>
                  </td>
                  <td>
                    <select value={r.setup} onChange={(e) => updateField(idx, 'setup', e.target.value)}>
                      <option value="SETUP-10">SETUP-10 (Datum)</option>
                      <option value="SETUP-20">SETUP-20 (Controlled)</option>
                    </select>
                  </td>
                  <td className="mono">
                    <strong>{r.feature}</strong>
                  </td>
                  <td>
                    <select value={r.process} onChange={(e) => updateField(idx, 'process', e.target.value)}>
                      {(catalog?.processes || []).map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.id} ({p.name})
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    <select value={r.machine_id} onChange={(e) => updateField(idx, 'machine_id', e.target.value)}>
                      {(catalog?.machines || []).map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name || m.id}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    <select value={r.tool_id} onChange={(e) => updateField(idx, 'tool_id', e.target.value)}>
                      {(catalog?.tools || []).map((tl) => (
                        <option key={tl.id} value={tl.id}>
                          {tl.name || tl.id}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    <input
                      className="input mono"
                      style={{ width: '74px' }}
                      value={r.vc_m_per_min}
                      onChange={(e) => updateField(idx, 'vc_m_per_min', e.target.value)}
                    />
                  </td>
                  <td>
                    <input
                      className="input mono"
                      style={{ width: '74px' }}
                      value={r.fz_mm_per_tooth}
                      onChange={(e) => updateField(idx, 'fz_mm_per_tooth', e.target.value)}
                    />
                  </td>
                  <td>
                    <input
                      className="input mono"
                      style={{ width: '68px' }}
                      value={r.depth_of_cut_mm}
                      onChange={(e) => updateField(idx, 'depth_of_cut_mm', e.target.value)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap', marginTop: '16px' }}>
          <input
            className="input"
            style={{ flex: 1, minWidth: '240px' }}
            placeholder="Optional engineering rationale in English (recorded in revision audit)..."
            value={note}
            onChange={(e) => setNote(e.target.value)}
          />
          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontSize: '12px',
              color: 'var(--ink-soft)',
              cursor: 'pointer',
              padding: '6px 10px',
              border: '1px solid var(--line)',
              background: 'var(--paper)',
              borderRadius: '2px',
            }}
            title={
              lang === 'zh'
                ? '勾选后将为无 CAPP 工序的未加工毛坯面施加低幅值（12 µm）宏观毛坯起伏先验，并在审计中独立标注 stock_surface_prior'
                : 'Applies a declared 12 µm macro blank undulation prior to unmachined stock faces (tagged separately as stock_surface_prior)'
            }
          >
            <input
              type="checkbox"
              checked={includeStockPrior}
              onChange={(e) => setIncludeStockPrior(e.target.checked)}
            />
            {lang === 'zh' ? '叠加未加工毛坯面先验 (Stock Prior)' : 'Include Stock Surface Prior'}
          </label>
          <button className="btn btn-teal" disabled={busy} onClick={handleRecompute}>
            {busy ? t.recomputing : t.recomputeBtn}
          </button>
        </div>

        {error && (
          <div className="callout error" style={{ marginTop: '14px', marginBottom: 0 }}>
            {error}
          </div>
        )}
      </div>

      {/* Expert Modification & Downstream SMS Impact Card */}
      {lastOutcome?.hitl_audit && (
        <div className="panel" style={{ borderTop: '3px solid var(--teal)' }}>
          <div className="panel-head">
            <div>
              <p className="eyebrow">HUMAN-IN-THE-LOOP REVISION AUDIT</p>
              <h3 className="serif-h2">
                {lang === 'zh'
                  ? '工艺修订量化记录与下游 SMS 响应变化'
                  : 'Expert Modification Record & Recomputed SMS Impact'}
              </h3>
            </div>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                className="btn btn-sm"
                onClick={() => onProceedToSms(lastOutcome.new_run_id)}
              >
                {lang === 'zh' ? '检视新版 3D SMS →' : 'Inspect Revised 3D SMS →'}
              </button>
              <button
                className="btn btn-primary btn-sm"
                onClick={() =>
                  onRevisionCreated(lastOutcome.new_run_id, lastOutcome.hitl_audit.parent_study_id || study.id)
                }
              >
                {t.compareWithParent}
              </button>
            </div>
          </div>

          <div className="grid-4">
            <div className="metric-box">
              <div className="metric-label">Levenshtein Edit Distance</div>
              <div className="metric-value">
                {lastOutcome.hitl_audit.expert_edit_metrics.sequence_levenshtein_distance} (
                {lastOutcome.hitl_audit.expert_edit_metrics.total_modifications} edits)
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Surface RMS (Before → After)</div>
              <div className="metric-value">
                {lastOutcome.hitl_audit.impact_delta.rms_deviation_before_um} →{' '}
                {lastOutcome.hitl_audit.impact_delta.rms_deviation_after_um} µm
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Min Conformance (Before → After)</div>
              <div className="metric-value">
                {(lastOutcome.hitl_audit.impact_delta.min_conformance_before * 100).toFixed(1)}% →{' '}
                {(lastOutcome.hitl_audit.impact_delta.min_conformance_after * 100).toFixed(1)}%
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Constraint Audit & Cost Delta</div>
              <div className="metric-value">
                {String(lastOutcome.hitl_audit.impact_delta.constraint_audit_after || '').toUpperCase()} (
                {lastOutcome.hitl_audit.impact_delta.cost_delta_usd >= 0 ? '+' : ''}$
                {lastOutcome.hitl_audit.impact_delta.cost_delta_usd})
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
