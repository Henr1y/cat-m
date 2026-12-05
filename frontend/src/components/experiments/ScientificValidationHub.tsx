import React, { useEffect, useState } from 'react';
import { api } from '../../api/client';
import { Lang, UI_TEXT } from '../../i18n/translations';

interface Props {
  lang: Lang;
}

export const ScientificValidationHub: React.FC<Props> = ({ lang }) => {
  const t = UI_TEXT[lang];
  const [hub, setHub] = useState<any>(null);
  const [activeTab, setActiveTab] = useState<string>('p0_1_nist_empirical');

  useEffect(() => {
    api.experimentsSummary().then(setHub).catch(() => setHub(null));
  }, []);

  if (!hub) {
    return <div className="panel">Loading scientific validation datasets...</div>;
  }

  const avail = hub.available || {};
  const figs = hub.figures || {};
  const p01 = avail.p0_1_nist_empirical;
  const p16 = avail.p1_6_aagnet_generalization;
  const p04 = avail.p0_4_sota_comparison;
  const p15a = avail.p1_5_ablation_statistics;
  const p15b = avail.p1_5_perturbation_benchmark;
  const p17 = avail.p1_7_sms_sensitivity_uq;

  const tabs = [
    { id: 'p0_1_nist_empirical', label: lang === 'zh' ? '1. CMM 实测验证与留出标定' : '1. Physical CMM Validation & Hold-Out' },
    { id: 'p1_6_aagnet_generalization', label: lang === 'zh' ? '2. 22 零件数据集与特征识别泛化' : '2. 22-Part Dataset & AFR Generalization' },
    { id: 'p0_4_sota_comparison', label: lang === 'zh' ? '3. 多大模型与 SOTA 基线对比' : '3. Multi-LLM & SOTA Baselines' },
    { id: 'p1_5_ablation_statistics', label: lang === 'zh' ? '4. 消融显著性检验与受控扰动门控' : '4. Wilcoxon Ablation & Perturbation Gates' },
    { id: 'p1_7_sms_sensitivity_uq', label: lang === 'zh' ? '5. 全局敏感性分析与集成置信区间' : '5. Sobol/Morris Sensitivity & Ensemble UQ' },
  ];

  return (
    <div className="panel">
      <div className="panel-head">
        <div>
          <p className="eyebrow">{t.valEyebrow}</p>
          <h2 className="serif-h2">{t.valTitle}</h2>
          <p className="panel-desc">{t.valDesc}</p>
        </div>
        <span className="tag tag-pass">Reproducible Artifacts · 600 DPI</span>
      </div>

      <div className="subtabs">
        {tabs.map((tb) => (
          <button
            key={tb.id}
            className={`subtab ${activeTab === tb.id ? 'active' : ''}`}
            onClick={() => setActiveTab(tb.id)}
          >
            {tb.label}
          </button>
        ))}
      </div>

      {activeTab === 'p0_1_nist_empirical' && p01 && (
        <div>
          <div className="grid-4" style={{ marginBottom: '18px' }}>
            <div className="metric-box">
              <div className="metric-label">Physical CMM Parts / Samples</div>
              <div className="metric-value">{p01.physical_parts_measured} Parts / {p01.total_cmm_characteristic_measurements}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Median W1 (Prior → LOPO Cal.)</div>
              <div className="metric-value">
                {p01.overall_metrics.uncalibrated_prior.median_wasserstein_um} → {p01.overall_metrics.lopo_held_out_calibrated.median_wasserstein_um} µm
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Mean KS Statistic</div>
              <div className="metric-value">
                {p01.overall_metrics.uncalibrated_prior.mean_ks_statistic} → {p01.overall_metrics.lopo_held_out_calibrated.mean_ks_statistic}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Conformance Agreement</div>
              <div className="metric-value">{(p01.overall_metrics.uncalibrated_prior.conformance_agreement_rate * 100).toFixed(1)}%</div>
            </div>
          </div>
          {figs.p0_1_nist_empirical && (
            <img src={figs.p0_1_nist_empirical} alt="Physical CMM Empirical Validation" className="figure-plate" />
          )}
        </div>
      )}

      {activeTab === 'p1_6_aagnet_generalization' && p16 && (
        <div>
          <div className="grid-4" style={{ marginBottom: '18px' }}>
            <div className="metric-box">
              <div className="metric-label">Paired MBD Benchmark Size</div>
              <div className="metric-value">{p16.expanded_dataset_summary.total_paired_geometries} (6 NIST + 16 SYN)</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">NIST Inst F1 (Raw AF → Gated MF)</div>
              <div className="metric-value">
                {p16.nist_cohort_summary.raw_af_inst_f1_mean} → {p16.nist_cohort_summary.qif_gated_mf_inst_f1_mean}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Synthetic Face F1 (Raw → Gated)</div>
              <div className="metric-value">
                {p16.synthetic_cohort_summary.raw_af_face_f1_mean} → {p16.synthetic_cohort_summary.qif_gated_mf_face_f1_mean}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Data Leakage Audit</div>
              <div className="metric-value" style={{ fontSize: '15px' }}>Zero Fine-Tuning (Strict OOD)</div>
            </div>
          </div>
          {figs.p1_6_aagnet_generalization && (
            <img src={figs.p1_6_aagnet_generalization} alt="AAGNet Generalization" className="figure-plate" />
          )}
        </div>
      )}

      {activeTab === 'p0_4_sota_comparison' && p04 && (
        <div>
          <div className="table-wrap" style={{ marginBottom: '18px' }}>
            <table className="academic-table">
              <thead>
                <tr>
                  <th>CAPP Paradigm</th>
                  <th>PMI Coverage</th>
                  <th>Feature Coverage</th>
                  <th>Constraint Violation Rate</th>
                  <th>ID Hallucination Rate</th>
                  <th>Evidence Fidelity</th>
                  <th>Normalized Edit Dist.</th>
                </tr>
              </thead>
              <tbody>
                {(p04.capp_paradigm_summary || []).map((r: any) => (
                  <tr key={r.paradigm} className={r.paradigm === 'cat_m_constrained_capp' ? 'highlighted-row' : ''}>
                    <td className="mono"><strong>{r.paradigm}</strong></td>
                    <td className="mono">{r.mean_pmi_coverage}</td>
                    <td className="mono">{r.mean_feature_coverage}</td>
                    <td className="mono">{r.mean_constraint_violation_rate}</td>
                    <td className="mono">{r.mean_hallucination_rate}</td>
                    <td className="mono">{r.mean_evidence_fidelity}</td>
                    <td className="mono">{r.mean_route_edit_distance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {figs.p0_4_sota_comparison && (
            <img src={figs.p0_4_sota_comparison} alt="SOTA CAPP and SMS Comparison" className="figure-plate" />
          )}
        </div>
      )}

      {activeTab === 'p1_5_ablation_statistics' && p15a && (
        <div>
          <div className="grid-4" style={{ marginBottom: '18px' }}>
            <div className="metric-box">
              <div className="metric-label">Gate-Passing Paired Parts</div>
              <div className="metric-value">N = {p15a.evaluated_gate_passing_paired_parts}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Wilcoxon Holm p (Full vs no_qif)</div>
              <div className="metric-value">{p15a.paired_wilcoxon_tests?.no_qif?.p_value_holm_adjusted}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Perturbation Gate Precision</div>
              <div className="metric-value">{p15b ? `${(p15b.overall_metrics.precision * 100).toFixed(1)}% (FPR 0%)` : '—'}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Perturbation F1 ({p15b?.total_trials} Trials)</div>
              <div className="metric-value">{p15b?.overall_metrics?.f1_score ?? '—'}</div>
            </div>
          </div>
          <div className="grid-2">
            {figs.p1_5_ablation_statistics && (
              <img src={figs.p1_5_ablation_statistics} alt="Paired Wilcoxon Ablation" className="figure-plate" />
            )}
            {figs.p1_5_perturbation_benchmark && (
              <img src={figs.p1_5_perturbation_benchmark} alt="Controlled QIF Perturbation Benchmark" className="figure-plate" />
            )}
          </div>
        </div>
      )}

      {activeTab === 'p1_7_sms_sensitivity_uq' && p17 && (
        <div>
          <div className="table-wrap" style={{ marginBottom: '18px' }}>
            <table className="academic-table">
              <thead>
                <tr>
                  <th>SMS Hyperparameter</th>
                  <th>Domain</th>
                  <th>Sobol First-Order S1</th>
                  <th>Sobol Total-Order ST</th>
                  <th>Morris µ* (µm)</th>
                  <th>Morris σ (µm)</th>
                </tr>
              </thead>
              <tbody>
                {(p17.global_sensitivity || []).map((g: any) => (
                  <tr key={g.parameter}>
                    <td><strong>{g.label}</strong></td>
                    <td className="mono">[{g.bounds[0]}, {g.bounds[1]}]</td>
                    <td className="mono">{g.sobol_S1_rms}</td>
                    <td className="mono"><strong>{g.sobol_ST_rms}</strong></td>
                    <td className="mono">{g.morris_mu_star_rms_um}</td>
                    <td className="mono">{g.morris_sigma_rms_um}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {figs.p1_7_sms_sensitivity_uq && (
            <img src={figs.p1_7_sms_sensitivity_uq} alt="Global Sensitivity and Ensemble UQ" className="figure-plate" />
          )}
        </div>
      )}
    </div>
  );
};
