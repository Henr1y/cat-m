import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, StudyResult } from '../../api/client';
import { Lang, UI_TEXT } from '../../i18n/translations';

declare global {
  namespace JSX {
    interface IntrinsicElements {
      'model-viewer': React.DetailedHTMLProps<React.HTMLAttributes<HTMLElement>, HTMLElement> & {
        src?: string;
        'camera-controls'?: boolean;
        'camera-orbit'?: string;
        'camera-target'?: string;
        'interaction-prompt'?: string;
        'shadow-intensity'?: string;
        exposure?: string;
      };
    }
  }
}

interface Props {
  study: StudyResult;
  lang: Lang;
  onBackToCapp: () => void;
  onGoToCompare: () => void;
}

function dirToCameraOrbit(dir?: number[] | null): string {
  if (!dir || dir.length < 3) return '38deg 64deg auto';
  const [dx, dy, dz] = dir;
  const norm = Math.hypot(dx, dy, dz) || 1;
  const nx = dx / norm;
  const ny = Math.max(-1, Math.min(1, dy / norm));
  const nz = dz / norm;
  const thetaDeg = (Math.atan2(nx, nz) * 180) / Math.PI;
  const phiDeg = Math.max(18, Math.min(162, (Math.acos(ny) * 180) / Math.PI));
  return `${thetaDeg.toFixed(1)}deg ${phiDeg.toFixed(1)}deg auto`;
}

export const Interactive3DEvidenceWorkspace: React.FC<Props> = ({
  study,
  lang,
  onBackToCapp,
  onGoToCompare,
}) => {
  const t = UI_TEXT[lang];
  const viewerRef = useRef<any>(null);
  const pointerDownRef = useRef<{ x: number; y: number } | null>(null);
  const pendingOrbitRef = useRef<string | null>(null);

  const [field, setField] = useState<'total' | 'systematic' | 'random'>('total');
  const [scale, setScale] = useState<0 | 1 | 25>(25);
  const [cmap, setCmap] = useState<'cmm' | 'magnitude' | 'coolwarm'>('cmm');
  const [contrast, setContrast] = useState<'robust' | 'linear'>('robust');
  const [edges, setEdges] = useState<'feature' | 'none' | 'mesh'>('feature');
  const [shaded, setShaded] = useState<boolean>(true);
  const [smoothMacro, setSmoothMacro] = useState<boolean>(true);
  const [banded, setBanded] = useState<boolean>(false);
  const [xrayHighlight, setXrayHighlight] = useState<boolean>(true);

  const [highlightedFaces, setHighlightedFaces] = useState<number[]>([]);
  const [highlightLabel, setHighlightLabel] = useState<string>('');
  const [selectedFaceId, setSelectedFaceId] = useState<number | null>(null);
  const [pickData, setPickData] = useState<any>(null);
  const [calcData, setCalcData] = useState<any>(null);
  const [meshLoading, setMeshLoading] = useState<boolean>(true);

  const initialOrbit = useMemo(
    () => dirToCameraOrbit(study.surface_review?.default_view_dir),
    [study.surface_review?.default_view_dir]
  );

  useEffect(() => {
    setHighlightedFaces([]);
    setHighlightLabel('');
    setSelectedFaceId(null);
    pendingOrbitRef.current = initialOrbit;
    api.pickLookup(study.id).then(setPickData).catch(() => setPickData(null));
    api.calculation(study.id).then(setCalcData).catch(() => setCalcData(null));
  }, [study.id, initialOrbit]);

  useEffect(() => {
    if (selectedFaceId !== null) {
      api.calculation(study.id, selectedFaceId).then(setCalcData).catch(() => {});
    }
  }, [selectedFaceId, study.id]);

  const glbUrl = useMemo(() => {
    const idEnc = encodeURIComponent(study.id);
    if (highlightedFaces.length > 0) {
      return (
        `/api/results/${idEnc}/highlight-surface?faces=${highlightedFaces.join(',')}` +
        `&field=${field}&scale=${scale}&cmap=${cmap}&contrast=${contrast}` +
        `&edges=${edges}&shaded=${shaded}&xray=${xrayHighlight}`
      );
    }
    return (
      `/api/results/${idEnc}/surface?field=${field}&scale=${scale}` +
      `&cmap=${cmap}&contrast=${contrast}&edges=${edges}&shaded=${shaded}` +
      `&smooth=${smoothMacro}&banded=${banded}`
    );
  }, [study.id, highlightedFaces, field, scale, cmap, contrast, edges, shaded, smoothMacro, banded, xrayHighlight]);

  // Show loading state whenever GLB URL updates and clear on model-viewer 'load'
  useEffect(() => {
    setMeshLoading(true);
    const mv = viewerRef.current;
    if (!mv) return;
    const onLoad = () => {
      setMeshLoading(false);
      if (pendingOrbitRef.current) {
        try {
          mv.cameraOrbit = pendingOrbitRef.current;
          mv.cameraTarget = '0m 0m 0m';
        } catch {
          // ignore if element unmounted
        }
        pendingOrbitRef.current = null;
      }
    };
    const onError = () => setMeshLoading(false);
    mv.addEventListener('load', onLoad);
    mv.addEventListener('error', onError);
    return () => {
      mv.removeEventListener('load', onLoad);
      mv.removeEventListener('error', onError);
    };
  }, [glbUrl]);

  const orbitToFaces = useCallback(
    (faceIds: number[]) => {
      if (!faceIds.length || !pickData?.faces?.length) return;
      const byId = new Map<number, any>();
      for (const f of pickData.faces) byId.set(f.face_id, f);
      let sx = 0;
      let sy = 0;
      let sz = 0;
      let count = 0;
      for (const fid of faceIds) {
        const rec = byId.get(fid);
        if (rec?.view_dir_norm && rec.view_dir_norm.length === 3) {
          sx += rec.view_dir_norm[0];
          sy += rec.view_dir_norm[1];
          sz += rec.view_dir_norm[2];
          count += 1;
        }
      }
      if (count > 0) {
        const orbit = dirToCameraOrbit([sx / count, sy / count, sz / count]);
        pendingOrbitRef.current = orbit;
        const mv = viewerRef.current;
        if (mv) {
          try {
            mv.cameraOrbit = orbit;
            mv.cameraTarget = '0m 0m 0m';
          } catch {
            // fallback handled on load
          }
        }
      }
    },
    [pickData]
  );

  const selectAndHighlightFaces = useCallback(
    (faceIds: number[], label: string, autoOrbit = true) => {
      const unique = Array.from(new Set(faceIds.filter((n) => Number.isFinite(n) && n >= 0)));
      if (!unique.length) return;
      setHighlightedFaces(unique);
      setSelectedFaceId(unique[0]);
      setHighlightLabel(label);
      if (autoOrbit) {
        orbitToFaces(unique);
      }
    },
    [orbitToFaces]
  );

  const clearSelection = () => {
    setHighlightedFaces([]);
    setHighlightLabel('');
    setSelectedFaceId(null);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLElement>) => {
    pointerDownRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleViewerClick = (e: React.MouseEvent<HTMLElement>) => {
    // Ignore drag-to-orbit gestures
    if (pointerDownRef.current) {
      const moved = Math.hypot(
        e.clientX - pointerDownRef.current.x,
        e.clientY - pointerDownRef.current.y
      );
      if (moved > 5) return;
    }
    const mv = viewerRef.current;
    if (!mv || typeof mv.positionAndNormalFromPoint !== 'function' || !pickData?.faces?.length) return;
    const hit = mv.positionAndNormalFromPoint(e.clientX, e.clientY);
    if (!hit?.position) return;
    const { x, y, z } = hit.position;
    let bestFace: number | null = null;
    let bestDist = Infinity;
    for (const f of pickData.faces) {
      for (const pt of f.sample_points_norm || []) {
        const d2 = (pt[0] - x) ** 2 + (pt[1] - y) ** 2 + (pt[2] - z) ** 2;
        if (d2 < bestDist) {
          bestDist = d2;
          bestFace = f.face_id;
        }
      }
    }
    if (bestFace !== null) {
      selectAndHighlightFaces([bestFace], `3D Pick · F${bestFace}`, false);
    }
  };

  const activeTrace =
    selectedFaceId !== null ? study.face_evidence_index?.[String(selectedFaceId)] : null;
  const activeFaceStat =
    selectedFaceId !== null ? study.surface_review?.face_stats?.[String(selectedFaceId)] : null;
  const fieldStats = study.surface_review?.fields?.[field];
  const displayBound =
    fieldStats
      ? contrast === 'robust'
        ? (fieldStats.p95_bound_um ?? fieldStats.bound_um)
        : fieldStats.bound_um
      : 0;
  const modeledIds = study.surface_review?.modeled_face_ids || [];
  const unmodeledIds = study.surface_review?.unmodeled_face_ids || [];

  return (
    <div>
      <div className="panel" style={{ padding: '16px 22px' }}>
        <div className="panel-head" style={{ marginBottom: '10px', paddingBottom: '10px' }}>
          <div>
            <p className="eyebrow">{t.smsSectionEyebrow}</p>
            <h2 className="serif-h2">
              {t.smsTitle} — {study.case_id}
            </h2>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            <button className="btn btn-sm" onClick={onBackToCapp}>
              ← {lang === 'zh' ? '返回修改 CAPP' : 'Back to CAPP Editor'}
            </button>
            <button className="btn btn-primary btn-sm" onClick={onGoToCompare}>
              {lang === 'zh' ? '下一步：多方案对比 →' : 'Next: Plan Comparison →'}
            </button>
          </div>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
          <span style={{ fontSize: '12.5px', color: 'var(--muted)' }}>
            {lang === 'zh'
              ? `已建模加工面 ${modeledIds.length}/${study.surface_review?.face_count || 0}（灰色面为无 CAPP 加工工序的毛坯/非受控表面）；点击 3D 面或右侧表格行将自动旋转视角并透视高亮。`
              : `Modeled faces: ${modeledIds.length}/${study.surface_review?.face_count || 0} (gray faces carry no CAPP operation). Click any 3D surface or table row to auto-orbit & X-ray highlight.`}
          </span>
          {highlightedFaces.length > 0 && (
            <button className="btn btn-sm" onClick={clearSelection}>
              {t.clearHighlight} ({highlightedFaces.length})
            </button>
          )}
        </div>
      </div>

      <div className="split-inspector">
        {/* Left: 3D Physical-Scale Predictive SMS + Exact Vertex Derivation */}
        <div>
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3 className="serif-h3" style={{ margin: 0 }}>
                  {lang === 'zh' ? '3D 预测肤面模型 (SMS) 与表面拾取' : '3D Predictive Skin Model Shape (SMS)'}
                </h3>
              </div>
              <span className="tag mono">
                {study.surface_review?.face_count || 0} Faces · {modeledIds.length} Modeled ·{' '}
                {(study.surface_review?.triangle_count || 0).toLocaleString()} Tris
              </span>
            </div>

            <div className="viewer-controls-grid">
              <select value={field} onChange={(e) => setField(e.target.value as any)} title="Deviation Field">
                <option value="total">{lang === 'zh' ? '总法向偏差 (Total, µm)' : 'Total Deviation (µm)'}</option>
                <option value="systematic">{lang === 'zh' ? '系统误差分量 (Systematic)' : 'Systematic Error (µm)'}</option>
                <option value="random">{lang === 'zh' ? '空间随机残差 (Random KL)' : 'Random Residual (µm)'}</option>
              </select>

              <select value={cmap} onChange={(e) => setCmap(e.target.value as any)} title="Color Map">
                <option value="cmm">
                  {lang === 'zh' ? 'CMM 高对比色谱（绿=名义，蓝/红=大偏差）' : 'CMM High-Contrast (Green=0, Blue/Red=Dev)'}
                </option>
                <option value="magnitude">
                  {lang === 'zh' ? '绝对偏差幅值 |δ|（深蓝=小，明红=大）' : 'Absolute Magnitude |δ| (Navy=Small, Red=Large)'}
                </option>
                <option value="coolwarm">
                  {lang === 'zh' ? '经典发散色谱 (Coolwarm)' : 'Classic Diverging (Coolwarm)'}
                </option>
              </select>

              <select value={contrast} onChange={(e) => setContrast(e.target.value as any)} title="Color Range">
                <option value="robust">
                  {lang === 'zh' ? 'P95 鲁棒高对比色阶' : 'P95 Robust Contrast'}
                </option>
                <option value="linear">
                  {lang === 'zh' ? '全局极值严格线性' : 'Full Min/Max Linear'}
                </option>
              </select>

              <select value={scale} onChange={(e) => setScale(Number(e.target.value) as any)} title="Geometry Exaggeration">
                <option value={0}>×0 Nominal</option>
                <option value={1}>×1 Physical</option>
                <option value={25}>×25 Exaggeration</option>
              </select>

              <select
                value={smoothMacro ? 'macro' : 'raw'}
                onChange={(e) => setSmoothMacro(e.target.value === 'macro')}
                title="Surface Representation Mode"
              >
                <option value="macro">
                  {lang === 'zh' ? '宏观平滑形貌 (Schleich–Anwer 视图)' : 'Macro Form Smoothed (Schleich–Anwer View)'}
                </option>
                <option value="raw">
                  {lang === 'zh' ? '原始多尺度逐顶点场 (Raw Audit)' : 'Raw Multi-Scale Vertex Field'}
                </option>
              </select>

              <select value={edges} onChange={(e) => setEdges(e.target.value as any)} title="Edge Overlay">
                <option value="feature">{lang === 'zh' ? 'CAD 锐边轮廓线（去噪推荐）' : 'Sharp CAD Feature Edges'}</option>
                <option value="none">{lang === 'zh' ? '纯平滑云图（无网格线）' : 'Smooth Surface Only'}</option>
                <option value="mesh">{lang === 'zh' ? '完整载体三角网（较慢）' : 'All Mesh Triangles (Slow)'}</option>
              </select>

              <label style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', fontSize: '12px', color: 'var(--ink-soft)', cursor: 'pointer' }}>
                <input type="checkbox" checked={banded} onChange={(e) => setBanded(e.target.checked)} />
                {lang === 'zh' ? '等高线分带' : 'Iso-Bands'}
              </label>

              <label style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', fontSize: '12px', color: 'var(--ink-soft)', cursor: 'pointer' }}>
                <input type="checkbox" checked={shaded} onChange={(e) => setShaded(e.target.checked)} />
                {lang === 'zh' ? '3D 光照立体感' : '3D Shading'}
              </label>
            </div>

            {highlightedFaces.length > 0 && (
              <div className="viewer-status-banner">
                <div>
                  <strong>{lang === 'zh' ? '当前高亮：' : 'Highlighted: '}</strong>
                  <span className="mono">{highlightLabel || highlightedFaces.map((f) => `F${f}`).join(', ')}</span>
                  {activeFaceStat && (
                    <span style={{ marginLeft: '8px', color: 'var(--muted)' }} className="mono">
                      {activeFaceStat.modeled
                        ? `${activeFaceStat.process} · PV ${activeFaceStat.p2v_um.toFixed(2)} µm · RMS ${activeFaceStat.rms_um.toFixed(2)} µm`
                        : lang === 'zh'
                          ? '未加工毛坯面（无 CAPP 工序，保留名义几何）'
                          : 'Unmodeled stock face (no CAPP operation)'}
                    </span>
                  )}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '11.5px', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={xrayHighlight}
                      onChange={(e) => setXrayHighlight(e.target.checked)}
                    />
                    {lang === 'zh' ? '半透明透视（查看背面/内孔）' : 'X-Ray Ghost Context'}
                  </label>
                  <button className="btn btn-sm" onClick={clearSelection}>
                    {lang === 'zh' ? '恢复云图' : 'Exit Highlight'}
                  </button>
                </div>
              </div>
            )}

            <div
              className="viewer-frame"
              onPointerDown={handlePointerDown}
              onClick={handleViewerClick}
            >
              {meshLoading && (
                <div className="viewer-loading-pill">
                  {lang === 'zh' ? '正在更新 3D 表面...' : 'Updating 3D surface...'}
                </div>
              )}
              <model-viewer
                ref={viewerRef}
                src={glbUrl}
                camera-controls
                camera-orbit={initialOrbit}
                camera-target="0m 0m 0m"
                interaction-prompt="none"
                shadow-intensity={shaded ? '0.25' : '0'}
                exposure={shaded ? '1.05' : '1.0'}
              />
            </div>

            {fieldStats && (
              <div style={{ marginTop: '10px' }}>
                <div className={`colorbar-strip cmap-${cmap}`} />
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: '11.5px',
                    color: 'var(--muted)',
                    marginTop: '4px',
                    gap: '8px',
                  }}
                  className="mono"
                >
                  {cmap === 'magnitude' ? (
                    <>
                      <span>0.00 µm ({lang === 'zh' ? '极小偏差' : 'Minimal'})</span>
                      <span>
                        {(displayBound * 0.5).toFixed(2)} µm (RMS {fieldStats.rms_um.toFixed(2)} µm ·{' '}
                        {lang === 'zh' ? '灰=未加工毛坯面' : 'Gray=Unmodeled'})
                      </span>
                      <span>
                        ≥{displayBound.toFixed(2)} µm ({contrast === 'robust' ? 'P95' : 'Max'})
                      </span>
                    </>
                  ) : (
                    <>
                      <span>
                        -{displayBound.toFixed(2)} µm ({contrast === 'robust' ? 'P95' : 'Min'})
                      </span>
                      <span>
                        0.00 µm ({cmap === 'cmm' ? (lang === 'zh' ? '绿=名义零偏差' : 'Green=Nominal') : 'Nominal'} · RMS{' '}
                        {fieldStats.rms_um.toFixed(2)} µm · {lang === 'zh' ? '灰=未加工面' : 'Gray=Unmodeled'})
                      </span>
                      <span>
                        +{displayBound.toFixed(2)} µm ({contrast === 'robust' ? 'P95' : 'Max'})
                      </span>
                    </>
                  )}
                </div>
              </div>
            )}

            {/* Modeled vs Unmodeled Face Chips */}
            <div style={{ marginTop: '14px' }}>
              <div style={{ fontSize: '11.5px', fontWeight: 600, color: 'var(--ink-soft)', marginBottom: '6px' }}>
                {lang === 'zh'
                  ? `已建模加工表面（${modeledIds.length} 个，点击自动定位视角并高亮）`
                  : `Modeled Machined Faces (${modeledIds.length} — Click to Orbit & Highlight)`}
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', maxHeight: '78px', overflowY: 'auto' }}>
                {modeledIds.slice(0, 64).map((fid) => {
                  const st = study.surface_review?.face_stats?.[String(fid)];
                  return (
                    <button
                      key={fid}
                      className={`btn btn-sm mono ${highlightedFaces.includes(fid) ? 'btn-selected' : ''}`}
                      title={st ? `Face ${fid}: ${st.process}, PV=${st.p2v_um} µm, RMS=${st.rms_um} µm` : `Face ${fid}`}
                      onClick={() => selectAndHighlightFaces([fid], `Face #${fid}`, true)}
                    >
                      F{fid}
                      {st ? ` (${st.p2v_um.toFixed(0)}µm)` : ''}
                    </button>
                  );
                })}
              </div>

              {unmodeledIds.length > 0 && (
                <div style={{ marginTop: '10px' }}>
                  <div style={{ fontSize: '11px', color: 'var(--muted)', marginBottom: '5px' }}>
                    {lang === 'zh'
                      ? `未建模毛坯/非受控表面（${unmodeledIds.length} 个，灰色显示：无 CAPP 加工工序，不施加虚构纹理）`
                      : `Unmodeled Stock Surfaces (${unmodeledIds.length}, shown gray — no CAPP operation assigned)`}
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', maxHeight: '56px', overflowY: 'auto' }}>
                    {unmodeledIds.slice(0, 32).map((fid) => (
                      <button
                        key={fid}
                        className={`btn btn-sm mono face-chip-unmodeled ${highlightedFaces.includes(fid) ? 'btn-selected' : ''}`}
                        title={lang === 'zh' ? `Face ${fid}: 无 CAPP 工序（保留名义载体）` : `Face ${fid}: Unprocessed nominal carrier`}
                        onClick={() => selectAndHighlightFaces([fid], `Unmodeled Stock Face #${fid}`, true)}
                      >
                        F{fid}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Exact Vertex Numerical Derivation Explorer */}
          {calcData && calcData.face_id !== undefined && (
            <div className="panel">
              <div className="panel-head">
                <div>
                  <h3 className="serif-h3" style={{ margin: 0 }}>
                    {lang === 'zh'
                      ? `CAPP → SMS 逐顶点数值推导核查 (Face ${calcData.face_id}, Vertex #${calcData.vertex_index})`
                      : `CAPP → SMS Vertex Numerical Audit (Face ${calcData.face_id}, Vertex #${calcData.vertex_index})`}
                  </h3>
                </div>
                <span className="tag tag-pass mono">
                  Residual: {(calcData.coordinate_residual_mm * 1e6).toFixed(3)} nm
                </span>
              </div>
              <div className="grid-3">
                <div className="metric-box">
                  <div className="metric-label">Prior Amplitude Budget</div>
                  <div className="metric-value">{((calcData.recomputed_prior_amplitude_mm || 0) * 1000).toFixed(2)} µm</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">δ_sys + δ_rnd = δ_total</div>
                  <div className="metric-value" style={{ fontSize: '15px' }}>
                    {(calcData.systematic_mm * 1000).toFixed(2)} + {(calcData.random_mm * 1000).toFixed(2)} ={' '}
                    {(calcData.total_mm * 1000).toFixed(2)} µm
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Final Operation & g(L)</div>
                  <div className="metric-value" style={{ fontSize: '15px' }}>
                    {calcData.process} (g={calcData.calibration?.length_factor?.toFixed(2)})
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right: Bidirectional Evidence Trace, Linked Virtual Metrology & Operations */}
        <div>
          {activeTrace && (
            <div className="callout warn" style={{ borderLeftWidth: '4px' }}>
              <div style={{ fontWeight: 700, marginBottom: '6px', color: 'var(--ink)' }}>
                {lang === 'zh'
                  ? `双向证据追溯 · AP242 Face #${activeTrace.face_id}`
                  : `Bidirectional Evidence Trace · AP242 Face #${activeTrace.face_id}`}
              </div>
              <div style={{ display: 'grid', gap: '3px', fontSize: '12px' }} className="mono">
                <div><strong>QIF Faces:</strong> {activeTrace.qif_face_ids.join(', ') || 'None'}</div>
                <div><strong>Datum Role:</strong> {activeTrace.datum_labels.join(', ') || 'Non-datum surface'}</div>
                <div><strong>Features:</strong> {activeTrace.feature_ids.join(', ') || 'Unassigned'}</div>
                <div><strong>AP242 PMIs:</strong> {activeTrace.pmi_ids.join(', ') || 'None'}</div>
                <div><strong>QIF Characteristics:</strong> {activeTrace.qif_characteristic_ids.join(', ') || 'None'}</div>
                <div>
                  <strong>CAPP Operations:</strong>{' '}
                  {activeTrace.operation_nos.length
                    ? activeTrace.operation_nos.map((n) => `OP-${n}`).join(', ')
                    : lang === 'zh'
                      ? '无加工工序（保留名义几何，不施加合成误差）'
                      : 'Unmodeled (no CAPP operation)'}
                </div>
              </div>
            </div>
          )}

          {/* Virtual CMM Conformance Table */}
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3 className="serif-h3" style={{ margin: 0 }}>
                  {lang === 'zh'
                    ? '虚拟三坐标测量与公差评估（点击行自动转视角高亮受控面）'
                    : 'Virtual Metrology & GD&T Assessment (Click to Orbit & Highlight)'}
                </h3>
              </div>
              <span className="tag tag-info">
                {(study.metrology?.characteristics || []).filter((c) => c.evaluation === 'evaluated').length} Evaluated
              </span>
            </div>
            <div className="table-wrap" style={{ maxHeight: '290px', overflowY: 'auto' }}>
              <table className="academic-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Kind</th>
                    <th>Faces</th>
                    <th>Tol (µm)</th>
                    <th>Pred (µm)</th>
                    <th>Conformance</th>
                  </tr>
                </thead>
                <tbody>
                  {(study.metrology?.characteristics || [])
                    .filter((c) => c.evaluation === 'evaluated')
                    .map((ch: any) => {
                      const tfaces: number[] = ch.target_face_ids || [];
                      const isHit =
                        tfaces.length > 0 &&
                        highlightedFaces.length > 0 &&
                        tfaces.every((f) => highlightedFaces.includes(f)) &&
                        highlightedFaces.length === tfaces.length;
                      const rate = ch.conformance_rate ?? 0;
                      return (
                        <tr
                          key={ch.characteristic_id}
                          className={isHit ? 'highlighted-row' : ''}
                          style={{ cursor: tfaces.length ? 'pointer' : 'default' }}
                          onClick={() => {
                            if (tfaces.length) {
                              selectAndHighlightFaces(
                                tfaces,
                                `${ch.characteristic_id} (${ch.evaluation_kind}) · ${tfaces.map((f) => `F${f}`).join(', ')}`,
                                true
                              );
                            }
                          }}
                        >
                          <td className="mono"><strong>{ch.characteristic_id}</strong></td>
                          <td>{ch.evaluation_kind}</td>
                          <td className="mono">{tfaces.map((f) => `F${f}`).join(', ') || '—'}</td>
                          <td className="mono">{ch.tolerance_mm ? (ch.tolerance_mm * 1000).toFixed(1) : '—'}</td>
                          <td className="mono">
                            {ch.predicted_value_mm?.mean !== undefined ? (ch.predicted_value_mm.mean * 1000).toFixed(2) : '—'}
                          </td>
                          <td>
                            <span className={`tag ${rate >= 0.95 ? 'tag-pass' : rate >= 0.7 ? 'tag-warn' : 'tag-fail'}`}>
                              {(rate * 100).toFixed(1)}%
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Linked CAPP Operations */}
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3 className="serif-h3" style={{ margin: 0 }}>
                  {lang === 'zh'
                    ? '驱动当前 SMS 的 CAPP 工序映射（点击行自动转视角高亮加工面）'
                    : 'Driving CAPP Operations (Click to Orbit & Highlight Faces)'}
                </h3>
              </div>
              <span className="tag">{study.operations.length} Operations</span>
            </div>
            <div className="table-wrap" style={{ maxHeight: '280px', overflowY: 'auto' }}>
              <table className="academic-table">
                <thead>
                  <tr>
                    <th>OP</th>
                    <th>Setup</th>
                    <th>Feature</th>
                    <th>Operation / Process</th>
                    <th>Faces</th>
                  </tr>
                </thead>
                <tbody>
                  {study.operations.map((op) => {
                    const isLinked =
                      op.faces.length > 0 &&
                      highlightedFaces.length === op.faces.length &&
                      op.faces.every((f) => highlightedFaces.includes(f));
                    return (
                      <tr
                        key={op.no}
                        className={isLinked ? 'highlighted-row' : ''}
                        style={{ cursor: op.faces.length ? 'pointer' : 'default' }}
                        onClick={() => {
                          if (op.faces.length) {
                            selectAndHighlightFaces(
                              op.faces,
                              `OP-${op.no} (${op.process}) · ${op.faces.map((f) => `F${f}`).join(', ')}`,
                              true
                            );
                          }
                        }}
                      >
                        <td className="mono"><strong>OP-{op.no}</strong></td>
                        <td className="mono">{op.setup}</td>
                        <td className="mono">{op.feature}</td>
                        <td>
                          <div><strong>{op.name}</strong></div>
                          <div style={{ fontSize: '11px', color: 'var(--muted)' }}>{op.process} · {op.tool}</div>
                        </td>
                        <td className="mono">{op.faces.map((f) => `F${f}`).join(', ') || '0'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
