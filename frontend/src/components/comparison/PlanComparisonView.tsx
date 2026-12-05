import React, { useEffect, useState } from 'react';
import { api } from '../../api/client';
import { Lang, UI_TEXT } from '../../i18n/translations';

interface Props {
  availableStudies: Array<{ id: string; label: string }>;
  initialLeft: string;
  initialRight: string;
  lang: Lang;
}

export const PlanComparisonView: React.FC<Props> = ({ availableStudies, initialLeft, initialRight, lang }) => {
  const t = UI_TEXT[lang];
  const [leftId, setLeftId] = useState<string>(initialLeft);
  const [rightId, setRightId] = useState<string>(initialRight);
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string>('');

  useEffect(() => {
    if (initialLeft) setLeftId(initialLeft);
    if (initialRight) setRightId(initialRight);
  }, [initialLeft, initialRight]);

  useEffect(() => {
    if (!leftId || !rightId) return;
    setError('');
    api
      .compare(leftId, rightId)
      .then(setData)
      .catch((e) => setError(e.message || String(e)));
  }, [leftId, rightId]);

  return (
    <div className="panel">
      <div className="panel-head">
        <div>
          <p className="eyebrow">{t.compareEyebrow}</p>
          <h2 className="serif-h2">{t.compareTitle}</h2>
        </div>
        <span className="tag tag-info">Dual-Viewport Quantitative Diff</span>
      </div>

      <div className="grid-2" style={{ marginBottom: '16px' }}>
        <div className="form-field">
          <label>{t.leftStudy}</label>
          <select value={leftId} onChange={(e) => setLeftId(e.target.value)}>
            {availableStudies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>
        <div className="form-field">
          <label>{t.rightStudy}</label>
          <select value={rightId} onChange={(e) => setRightId(e.target.value)}>
            {availableStudies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="callout error">{error}</div>}

      {data && (
        <>
          <div className="grid-4" style={{ marginBottom: '18px' }}>
            <div className="metric-box">
              <div className="metric-label">Surface RMS (Left vs. Right)</div>
              <div className="metric-value">
                {data.left.surface_metrics.rms_um} vs. {data.right.surface_metrics.rms_um} µm
              </div>
              <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '3px' }} className="mono">
                Δ = {data.summary_delta.rms_delta_um >= 0 ? '+' : ''}
                {data.summary_delta.rms_delta_um} µm
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Min Conformance (L vs. R)</div>
              <div className="metric-value">
                {data.left.conformance_summary.min_conformance_rate !== null
                  ? `${(data.left.conformance_summary.min_conformance_rate * 100).toFixed(1)}%`
                  : '—'}{' '}
                vs.{' '}
                {data.right.conformance_summary.min_conformance_rate !== null
                  ? `${(data.right.conformance_summary.min_conformance_rate * 100).toFixed(1)}%`
                  : '—'}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Operations / Setups</div>
              <div className="metric-value">
                {data.left.economics.operation_count} / {data.left.economics.setup_count} vs.{' '}
                {data.right.economics.operation_count} / {data.right.economics.setup_count}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Estimated Unit Cost Index</div>
              <div className="metric-value">
                ${data.left.economics.estimated_batch_unit_cost_usd} vs. $
                {data.right.economics.estimated_batch_unit_cost_usd}
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: '20px' }}>
            <div className="panel" style={{ margin: 0, padding: '14px 16px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '10px', fontSize: '13px' }}>
                <strong>Left: {data.left.case_id} ({data.left.planning_strategy})</strong>
                <span className="tag mono">±{data.left.surface_metrics.bound_um} µm</span>
              </div>
              <div className="viewer-frame" style={{ height: '340px' }}>
                <model-viewer src={data.left.surface_glb_url} camera-controls interaction-prompt="none" shadow-intensity="0" exposure="1.0" />
              </div>
            </div>
            <div className="panel" style={{ margin: 0, padding: '14px 16px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '10px', fontSize: '13px' }}>
                <strong>Right: {data.right.case_id} ({data.right.planning_strategy})</strong>
                <span className="tag tag-pass mono">±{data.right.surface_metrics.bound_um} µm</span>
              </div>
              <div className="viewer-frame" style={{ height: '340px' }}>
                <model-viewer src={data.right.surface_glb_url} camera-controls interaction-prompt="none" shadow-intensity="0" exposure="1.0" />
              </div>
            </div>
          </div>

          {data.characteristic_comparison?.length > 0 && (
            <div>
              <h3 className="serif-h3">
                {lang === 'zh'
                  ? '共享特性预测误差与符合性逐项对比表'
                  : 'Shared Characteristic Error & Conformance Comparison'}
              </h3>
              <div className="table-wrap">
                <table className="academic-table">
                  <thead>
                    <tr>
                      <th>Characteristic</th>
                      <th>Kind</th>
                      <th>Tolerance (µm)</th>
                      <th>Left Pred (µm)</th>
                      <th>Right Pred (µm)</th>
                      <th>Delta (µm)</th>
                      <th>Left Conf.</th>
                      <th>Right Conf.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.characteristic_comparison.map((c: any) => (
                      <tr key={c.characteristic_id}>
                        <td className="mono"><strong>{c.characteristic_id}</strong> ({c.name})</td>
                        <td>{c.kind}</td>
                        <td className="mono">{c.tolerance_um ?? '—'}</td>
                        <td className="mono">{c.left_mean_um}</td>
                        <td className="mono">{c.right_mean_um}</td>
                        <td
                          className="mono"
                          style={{ color: c.delta_mean_um <= 0 ? 'var(--pass-ink)' : 'var(--fail-ink)', fontWeight: 600 }}
                        >
                          {c.delta_mean_um > 0 ? '+' : ''}
                          {c.delta_mean_um}
                        </td>
                        <td className="mono">{c.left_conformance !== null ? `${(c.left_conformance * 100).toFixed(1)}%` : '—'}</td>
                        <td className="mono">{c.right_conformance !== null ? `${(c.right_conformance * 100).toFixed(1)}%` : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
