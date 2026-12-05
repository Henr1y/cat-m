import React, { useEffect, useMemo, useState } from 'react';
import { api, ExampleItem, HealthInfo, StudyResult } from './api/client';
import { PlanComparisonView } from './components/comparison/PlanComparisonView';
import { PipelineDagView } from './components/dag/PipelineDagView';
import { ScientificValidationHub } from './components/experiments/ScientificValidationHub';
import { HitlRouteEditor } from './components/hitl/HitlRouteEditor';
import { Interactive3DEvidenceWorkspace } from './components/viewer3d/Interactive3DEvidenceWorkspace';
import { Lang, UI_TEXT } from './i18n/translations';

// Strict sequential engineering workflow order:
// 01 Upload & Cases -> 02 Pipeline & Gates (DAG) -> 03 CAPP & HITL -> 04 Skin Model Shape -> 05 Comparison -> 06 Validation
type TabId = 'upload' | 'dag' | 'capp' | 'sms' | 'compare' | 'validation';

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>('zh');
  const t = UI_TEXT[lang];

  const [tab, setTab] = useState<TabId>('upload');
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [catalog, setCatalog] = useState<any>(null);
  const [nistExamples, setNistExamples] = useState<ExampleItem[]>([]);
  const [synExamples, setSynExamples] = useState<ExampleItem[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [activeId, setActiveId] = useState<string>('archive-CTC-01');
  const [study, setStudy] = useState<StudyResult | null>(null);
  const [loadingStudy, setLoadingStudy] = useState<boolean>(false);

  // Paired upload form state
  const [ap242File, setAp242File] = useState<File | null>(null);
  const [qifFile, setQifFile] = useState<File | null>(null);
  const [material, setMaterial] = useState<string>('Aluminum 6061-T6');
  const [execMode, setExecMode] = useState<'llm' | 'rules'>('llm');
  const [provider, setProvider] = useState<string>('');
  const [notes, setNotes] = useState<string>('');
  const [uploadMsg, setUploadMsg] = useState<string>('');
  const [uploadErr, setUploadErr] = useState<boolean>(false);
  const [labToken, setLabToken] = useState<string>(localStorage.getItem('cat_m_lab_token') || '');

  // Side-by-side comparison state
  const [compLeft, setCompLeft] = useState<string>('archive-CTC-01');
  const [compRight, setCompRight] = useState<string>('syn-SYN-04');

  const refreshLists = async () => {
    try {
      const [h, cat, ex, syn, r] = await Promise.all([
        api.health(),
        api.catalog(),
        api.examples(),
        api.syntheticExamples(),
        api.runs(),
      ]);
      setHealth(h);
      setCatalog(cat);
      setNistExamples(ex);
      setSynExamples(syn);
      setRuns(r);
    } catch {
      // ignore transient errors
    }
  };

  useEffect(() => {
    refreshLists();
    const timer = setInterval(() => {
      api.runs().then(setRuns).catch(() => {});
    }, 4000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!activeId) return;
    setLoadingStudy(true);
    api
      .result(activeId)
      .then((res) => setStudy(res))
      .catch(() => {})
      .finally(() => setLoadingStudy(false));
  }, [activeId]);

  const openStudy = (id: string, targetTab: TabId = 'capp') => {
    setActiveId(id);
    setTab(targetTab);
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setUploadErr(false);
    if (!ap242File || !qifFile) {
      setUploadErr(true);
      setUploadMsg(
        lang === 'zh'
          ? '请同时提供匹配的 STEP AP242 与 QIF 3.0 MBD 文件。'
          : 'Both STEP AP242 and QIF 3.0 MBD files are required.'
      );
      return;
    }
    const fd = new FormData();
    fd.append('ap242', ap242File);
    fd.append('qif', qifFile);
    fd.append('material', material);
    fd.append('notes', notes);
    fd.append('execution_mode', execMode);
    if (provider) fd.append('provider', provider);
    try {
      const job = await api.submitUpload(fd);
      setUploadMsg(`Enqueued run ${job.id} (status: ${job.state}).`);
      refreshLists();
    } catch (err: any) {
      setUploadErr(true);
      setUploadMsg(`Input Gate Rejected: ${err.message}`);
    }
  };

  const availableComparisonStudies = useMemo(() => {
    const items: Array<{ id: string; label: string }> = [];
    for (const ex of nistExamples) {
      if (ex.archived_result) {
        items.push({ id: ex.id, label: `[NIST Archive] ${ex.case_id}` });
      }
    }
    for (const sx of synExamples) {
      if (sx.precomputed_ready) {
        items.push({ id: sx.id, label: `[Parametric Benchmark] ${sx.case_id} — ${sx.title}` });
      }
    }
    for (const r of runs) {
      if (r.state === 'completed') {
        items.push({
          id: r.id,
          label: `[${r.execution_mode === 'hitl' ? 'HITL Revision' : 'Run'}] ${r.case_id || r.id.slice(0, 8)} (${r.id.slice(0, 6)})`,
        });
      }
    }
    return items;
  }, [nistExamples, synExamples, runs]);

  const workflowTabs: Array<{ id: TabId; num: string; label: string; shortLabel: string }> = [
    { id: 'upload', num: '01', label: t.navUpload, shortLabel: t.step1Short },
    { id: 'dag', num: '02', label: t.navDag, shortLabel: t.step2Short },
    { id: 'capp', num: '03', label: t.navCapp, shortLabel: t.step3Short },
    { id: 'sms', num: '04', label: t.navSms, shortLabel: t.step4Short },
    { id: 'compare', num: '05', label: t.navCompare, shortLabel: t.step5Short },
    { id: 'validation', num: '06', label: t.navValidation, shortLabel: t.step6Short },
  ];

  return (
    <div className="app-shell">
      {/* Clean White Academic Masthead */}
      <header className="masthead">
        <div className="brand-block">
          <h1 className="brand-mark">{t.brand}</h1>
          <span className="brand-sub">{t.brandSub}</span>
        </div>
        <div className="masthead-controls">
          {health && (
            <span className="meta-pill">
              v{health.version} · {health.provider || 'offline'} ({health.model})
            </span>
          )}
          <input
            className="input"
            style={{ width: '132px', padding: '4px 8px', fontSize: '11.5px' }}
            placeholder={t.labAuthPlaceholder}
            value={labToken}
            onChange={(e) => {
              setLabToken(e.target.value);
              localStorage.setItem('cat_m_lab_token', e.target.value);
            }}
          />
          <button
            className="btn btn-sm"
            onClick={() => openStudy('archive-CTC-01', 'capp')}
          >
            {t.guidedBtn}
          </button>
          <button
            className="btn btn-sm"
            onClick={() => setLang(lang === 'en' ? 'zh' : 'en')}
          >
            {lang === 'en' ? '中文' : 'English'}
          </button>
        </div>
      </header>

      {/* Ordered Sequential Underline Navigation */}
      <nav className="nav-strip" aria-label="Research Workflow Navigation">
        <div className="nav-tabs">
          {workflowTabs.map((item) => (
            <button
              key={item.id}
              className={`nav-tab ${tab === item.id ? 'active' : ''}`}
              onClick={() => setTab(item.id)}
            >
              <span className="nav-num">{item.num}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </div>

        {study && (
          <div className="active-study-bar">
            <span>{t.activeStudy}:</span>
            <strong>{study.case_id}</strong>
            {study.archived && <span className="tag">{t.archivedBadge}</span>}
            {study.origin === 'hitl_engineer_revision' && <span className="tag tag-pass">{t.hitlBadge}</span>}
          </div>
        )}
      </nav>

      <main className="main-container">
        {/* Editorial Heading & Method Flow Strip (only shown on Stage 01 landing to keep downstream views crisp) */}
        {tab === 'upload' && (
          <>
            <div className="page-heading">
              <p className="eyebrow">{t.heroEyebrow}</p>
              <h1 className="serif-h1">{t.heroTitle}</h1>
              <p className="lead">{t.heroLead}</p>
            </div>

            <div className="method-strip" aria-label="Technical Route">
              {workflowTabs.map((item, idx) => (
                <React.Fragment key={item.id}>
                  <button
                    className={`method-step ${tab === item.id ? 'current' : ''}`}
                    onClick={() => setTab(item.id)}
                  >
                    <span className="mono">{item.num}</span>
                    <b>{item.shortLabel}</b>
                  </button>
                  {idx < workflowTabs.length - 1 && <span className="method-arrow">→</span>}
                </React.Fragment>
              ))}
            </div>
          </>
        )}

        {/* STAGE 01: Upload, Run Queue & Benchmark Cases */}
        {tab === 'upload' && (
          <>
            <div className="workspace-grid">
              <section className="panel">
                <div className="panel-head">
                  <div>
                    <p className="eyebrow">{t.uploadEyebrow}</p>
                    <h2 className="serif-h2">{t.uploadTitle}</h2>
                    <p className="panel-desc">{t.uploadDesc}</p>
                  </div>
                  <span className="tag">Both Inputs Required</span>
                </div>

                <form onSubmit={handleUploadSubmit}>
                  <div className="file-grid">
                    <div className="file-box">
                      <span className="file-index">A</span>
                      <strong>{t.ap242Label}</strong>
                      <small>{t.ap242Hint}</small>
                      <input type="file" accept=".stp,.step,.p21" onChange={(e) => setAp242File(e.target.files?.[0] || null)} />
                    </div>
                    <div className="file-box">
                      <span className="file-index">B</span>
                      <strong>{t.qifLabel}</strong>
                      <small>{t.qifHint}</small>
                      <input type="file" accept=".qif,.xml" onChange={(e) => setQifFile(e.target.files?.[0] || null)} />
                    </div>
                  </div>

                  <div className="grid-3">
                    <div className="form-field">
                      <label>{t.materialLabel}</label>
                      <input className="input" value={material} onChange={(e) => setMaterial(e.target.value)} />
                    </div>
                    <div className="form-field">
                      <label>{t.modeLabel}</label>
                      <select value={execMode} onChange={(e) => setExecMode(e.target.value as any)}>
                        <option value="llm">{t.modeLlm}</option>
                        <option value="rules">{t.modeRules}</option>
                      </select>
                    </div>
                    <div className="form-field">
                      <label>{t.providerLabel}</label>
                      <select value={provider} onChange={(e) => setProvider(e.target.value)}>
                        <option value="">Default (.env)</option>
                        {(health?.providers || []).map((p) => (
                          <option key={p.name} value={p.name}>
                            {p.name} — {p.model} {p.ready ? '(ready)' : '(configure key in .env)'}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="form-field">
                    <label>{t.notesLabel}</label>
                    <input
                      className="input"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      placeholder="e.g., Maintain Datum A flatness <= 0.02 mm; standard 3-axis machining center"
                    />
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                    <button type="submit" className="btn btn-primary">
                      {t.submitRun} →
                    </button>
                  </div>
                  {uploadMsg && (
                    <div className={`callout ${uploadErr ? 'error' : ''}`} style={{ marginTop: '14px', marginBottom: 0 }}>
                      {uploadMsg}
                    </div>
                  )}
                </form>
              </section>

              <aside className="panel">
                <div className="panel-head">
                  <div>
                    <p className="eyebrow">PERSISTENT QUEUE</p>
                    <h3 className="serif-h3" style={{ margin: 0 }}>{t.runQueueTitle}</h3>
                  </div>
                  <span className="tag mono">{runs.length} Runs</span>
                </div>
                <div className="table-wrap" style={{ maxHeight: '365px', overflowY: 'auto' }}>
                  <table className="academic-table">
                    <thead>
                      <tr>
                        <th>Study</th>
                        <th>Mode</th>
                        <th>Status</th>
                        <th>Inspect</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.slice(0, 20).map((r) => (
                        <tr key={r.id}>
                          <td>
                            <div className="mono"><strong>{r.case_id || 'UPLOAD'}</strong></div>
                            <div style={{ fontSize: '10.5px', color: 'var(--muted)' }} className="mono">{r.id.slice(0, 10)}</div>
                          </td>
                          <td>{r.execution_mode}</td>
                          <td>
                            <span
                              className={`tag ${
                                r.state === 'completed' ? 'tag-pass' : r.state === 'failed' ? 'tag-fail' : 'tag-warn'
                              }`}
                            >
                              {r.state}
                            </span>
                          </td>
                          <td style={{ whiteSpace: 'nowrap' }}>
                            {r.state === 'completed' && (
                              <div style={{ display: 'flex', gap: '4px' }}>
                                <button className="btn btn-sm" onClick={() => openStudy(r.id, 'capp')}>
                                  CAPP
                                </button>
                                <button className="btn btn-sm btn-primary" onClick={() => openStudy(r.id, 'sms')}>
                                  SMS
                                </button>
                              </div>
                            )}
                            {(r.state === 'queued' || r.state === 'running') && (
                              <button className="btn btn-sm" onClick={() => api.cancelRun(r.id).then(refreshLists)}>
                                Cancel
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </aside>
            </div>

            {/* Official NIST Examples */}
            <section className="panel">
              <div className="panel-head">
                <div>
                  <p className="eyebrow">IMMUTABLE ARCHIVED REFERENCE STUDIES</p>
                  <h2 className="serif-h2">{t.nistExamplesTitle}</h2>
                  <p className="panel-desc">{t.nistExamplesDesc}</p>
                </div>
                <span className="tag">6 Official NIST Pairs</span>
              </div>
              <div className="grid-3">
                {nistExamples.map((ex) => (
                  <div key={ex.case_id} className="example-card">
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                        <h3 className="example-card-title">{ex.case_id}</h3>
                        <span className={`tag ${ex.archived_result ? 'tag-pass' : 'tag-warn'}`}>
                          {ex.archived_result ? 'Gate Passed' : 'Conflict Control'}
                        </span>
                      </div>
                      <div style={{ fontSize: '12px', color: 'var(--muted)' }}>{ex.role}</div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                      {ex.archived_result && (
                        <>
                          <button className="btn btn-sm btn-primary" onClick={() => openStudy(ex.id, 'capp')}>
                            {t.inspectCapp}
                          </button>
                          <button className="btn btn-sm" onClick={() => openStudy(ex.id, 'sms')}>
                            {t.inspectSms}
                          </button>
                        </>
                      )}
                      <button
                        className="btn btn-sm"
                        onClick={() =>
                          api
                            .rerunExample(ex.case_id, execMode, provider)
                            .then(refreshLists)
                            .catch((e) => {
                              setUploadErr(true);
                              setUploadMsg(e.message);
                            })
                        }
                      >
                        {t.rerun}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Expanded Parametric Synthetic MBD Benchmark */}
            <section className="panel">
              <div className="panel-head">
                <div>
                  <p className="eyebrow">EXPANDED PARAMETRIC BENCHMARK</p>
                  <h2 className="serif-h2">{t.synExamplesTitle}</h2>
                  <p className="panel-desc">{t.synExamplesDesc}</p>
                </div>
                <span className="tag tag-info">{synExamples.length} Independent Geometries</span>
              </div>
              <div className="grid-4">
                {synExamples.map((sx) => (
                  <div key={sx.case_id} className="example-card synthetic">
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                        <strong className="mono" style={{ fontSize: '14px' }}>{sx.case_id}</strong>
                        <span className="tag mono">{sx.face_count}F · {sx.pmi_count} PMI</span>
                      </div>
                      <div style={{ fontSize: '12.5px', fontWeight: 500, color: 'var(--ink)' }}>{sx.title}</div>
                      <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '2px' }}>{sx.material}</div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {sx.precomputed_ready && (
                        <>
                          <button className="btn btn-sm btn-primary" onClick={() => openStudy(sx.id, 'capp')}>
                            {t.inspectCapp}
                          </button>
                          <button className="btn btn-sm" onClick={() => openStudy(sx.id, 'sms')}>
                            {t.inspectSms}
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </>
        )}

        {/* STAGE 02: 21-Stage Execution DAG */}
        {tab === 'dag' && study && !loadingStudy && (
          <PipelineDagView study={study} lang={lang} onNextToCapp={() => setTab('capp')} />
        )}

        {/* STAGE 03: CAPP Generation, Audit & Human-in-the-Loop Route Editing */}
        {tab === 'capp' && study && !loadingStudy && (
          <HitlRouteEditor
            study={study}
            catalog={catalog}
            lang={lang}
            onProceedToSms={(targetId) => {
              setActiveId(targetId);
              setTab('sms');
            }}
            onRevisionCreated={(newRunId, parentId) => {
              refreshLists();
              setCompLeft(parentId);
              setCompRight(newRunId);
              setActiveId(newRunId);
              setTab('compare');
            }}
          />
        )}

        {/* STAGE 04: Skin Model Shape (SMS), 3D Traceability & Virtual Metrology */}
        {tab === 'sms' && study && !loadingStudy && (
          <Interactive3DEvidenceWorkspace
            study={study}
            lang={lang}
            onBackToCapp={() => setTab('capp')}
            onGoToCompare={() => {
              setCompLeft(study.parent_study_id || 'archive-CTC-01');
              setCompRight(study.id);
              setTab('compare');
            }}
          />
        )}

        {/* STAGE 05: Side-by-Side Plan Comparison */}
        {tab === 'compare' && (
          <PlanComparisonView
            availableStudies={availableComparisonStudies}
            initialLeft={compLeft}
            initialRight={compRight}
            lang={lang}
          />
        )}

        {/* STAGE 06: Scientific Validation & Benchmark Center (Journal-Neutral) */}
        {tab === 'validation' && <ScientificValidationHub lang={lang} />}
      </main>

      <footer className="site-footer">
        <span>{t.footerLeft}</span>
        <span>{t.footerRight}</span>
      </footer>
    </div>
  );
};
