export interface ProviderInfo {
  name: string;
  label: string;
  model: string;
  base_url: string;
  api_style: string;
  ready: boolean;
  is_default_active: boolean;
}

export interface HealthInfo {
  application: string;
  version: string;
  input_contract: string;
  llm_configured: boolean;
  provider?: string | null;
  model: string;
  providers?: ProviderInfo[];
  aagnet_assets_ready: boolean;
  auth_required?: boolean;
}

export interface ExampleItem {
  id: string;
  case_id: string;
  latest_run_id?: string | null;
  archived_result?: boolean;
  precomputed_ready?: boolean;
  title?: string;
  material?: string;
  face_count?: number;
  feature_count?: number;
  pmi_count?: number;
  ap242_name: string;
  qif_name: string;
  role?: string;
}

export interface OperationRecord {
  no: number;
  original_operation_no?: number;
  setup: string;
  feature: string;
  process: string;
  name: string;
  faces: number[];
  machine: string;
  machine_id?: string;
  tool: string;
  tool_id?: string;
  parameters: Record<string, string | number>;
  requirements: string[];
  predecessors: number[];
  purpose?: string;
  surface_risk?: string;
}

export interface StageTraceItem {
  stage: number;
  name: string;
  status: string;
  seconds: number;
  reason?: string;
  error?: string;
}

export interface StudyResult {
  id: string;
  archived: boolean;
  case_id: string;
  parent_study_id?: string | null;
  origin?: string | null;
  input_mode: string;
  material: string;
  capp_audit: string;
  constraint_audit_detail?: {
    status?: string;
    checks?: Array<{ check_id: string; status: string; message: string }>;
  };
  operations: OperationRecord[];
  economics?: {
    operation_count: number;
    setup_count: number;
    unique_tool_count: number;
    estimated_machining_minutes: number;
    estimated_total_cycle_minutes: number;
    estimated_batch_unit_cost_usd: number;
  };
  identity: Record<string, any>;
  association: Record<string, any>;
  conflicts: Record<string, any>;
  metrology: {
    summary?: Record<string, any>;
    characteristics?: Array<Record<string, any>>;
  };
  surface_review: {
    available: boolean;
    fields?: Record<
      string,
      {
        bound_um: number;
        p95_bound_um?: number;
        p98_bound_um?: number;
        minimum_um: number;
        maximum_um: number;
        rms_um: number;
      }
    >;
    vertex_count?: number;
    triangle_count?: number;
    face_count?: number;
    modeled_face_ids?: number[];
    unmodeled_face_ids?: number[];
    default_view_dir?: [number, number, number];
    face_stats?: Record<
      string,
      {
        face_id: number;
        modeled: boolean;
        process: string;
        triangle_count: number;
        rms_um: number;
        p2v_um: number;
        max_abs_um: number;
      }
    >;
  };
  stage_trace: StageTraceItem[];
  face_evidence_index: Record<
    string,
    {
      face_id: number;
      qif_face_ids: number[];
      feature_ids: string[];
      operation_nos: number[];
      pmi_ids: string[];
      qif_characteristic_ids: string[];
      datum_labels: string[];
    }
  >;
  evidence_graph: {
    nodes: Array<{ id: string; kind: string; source_id: any; [k: string]: any }>;
    edges: Array<{ from: string; to: string; relation: string }>;
  };
  evidence_counts: Record<string, number>;
  hitl_audit?: Record<string, any> | null;
  assets: string[];
  figures: string[];
  boundary: string;
  archive_notice?: string;
}

function authHeaders(): HeadersInit {
  const token = localStorage.getItem('cat_m_lab_token') || '';
  return token ? { 'X-Lab-Token': token } : {};
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...authHeaders(),
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => fetchJson<HealthInfo>('/api/health'),
  catalog: () => fetchJson<{ machines: any[]; tools: any[]; processes: any[]; providers: ProviderInfo[] }>('/api/catalog'),
  examples: () => fetchJson<ExampleItem[]>('/api/examples'),
  syntheticExamples: () => fetchJson<ExampleItem[]>('/api/synthetic-examples'),
  runs: () => fetchJson<any[]>('/api/runs'),
  runStatus: (id: string) => fetchJson<any>(`/api/runs/${id}`),
  cancelRun: (id: string) => fetchJson<any>(`/api/runs/${id}/cancel`, { method: 'POST' }),
  submitUpload: (formData: FormData) => fetchJson<any>('/api/runs', { method: 'POST', body: formData }),
  rerunExample: (caseId: string, mode: 'llm' | 'rules', provider: string) => {
    const fd = new FormData();
    fd.append('execution_mode', mode);
    if (provider) fd.append('provider', provider);
    return fetchJson<any>(`/api/examples/${encodeURIComponent(caseId)}/runs`, { method: 'POST', body: fd });
  },
  result: (id: string) => fetchJson<StudyResult>(`/api/results/${encodeURIComponent(id)}`),
  candidates: (id: string) => fetchJson<any[]>(`/api/results/${encodeURIComponent(id)}/candidates`),
  pickLookup: (id: string) => fetchJson<any>(`/api/results/${encodeURIComponent(id)}/pick-lookup`),
  calculation: (id: string, faceId?: number, vertexIndex?: number) => {
    const params = new URLSearchParams();
    if (faceId !== undefined) params.set('face_id', String(faceId));
    if (vertexIndex !== undefined) params.set('vertex_index', String(vertexIndex));
    const q = params.toString();
    return fetchJson<any>(`/api/results/${encodeURIComponent(id)}/calculation${q ? '?' + q : ''}`);
  },
  hitlRecompute: (id: string, payload: { operations: any[]; engineer_note: string; include_stock_prior?: boolean }) =>
    fetchJson<{ new_run_id: string; status: any; hitl_audit: any }>(`/api/results/${encodeURIComponent(id)}/hitl-recompute`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  compare: (left: string, right: string) =>
    fetchJson<any>(`/api/compare?left=${encodeURIComponent(left)}&right=${encodeURIComponent(right)}`),
  experimentsSummary: () => fetchJson<any>('/api/experiments/summary'),
};
