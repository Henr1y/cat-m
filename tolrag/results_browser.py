"""Static per-case results browser with a conversational evidence audit view.

Everything is baked into standalone HTML at generation time (no backend, no
fetch of JSON). Interactive GLB viewing uses a vendored model-viewer script.

Browser security note: Chrome/Edge block both ES-module scripts and fetch()
of local files under the file:// protocol, so interactive 3D requires the
pages to be served over HTTP. ``write_run_browser`` therefore also emits a
one-double-click ``view_results.bat`` that starts ``python -m http.server``
in the run directory and opens the browser. When a page is opened via
file:// the 3D panels degrade to pre-rendered figures plus an instruction
banner; every image is embedded inline, never behind a download link.
"""

from __future__ import annotations

import csv
import html
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import PROJECT_ROOT
from .step_geometry import normalize_scene

WEB_ASSETS = PROJECT_ROOT / "tools" / "web_assets"

_STYLE = """
:root{--ink:#1b1b1f;--muted:#5b5f66;--rule:#c8ccd2;--hair:#e6e8ec;--accent:#1f3a5f;
--paper:#fdfdfc;--panel:#ffffff;--llm:#eef2f8;--tool:#f4f4f2;--warn-bg:#fbf6e7;--warn-edge:#b08a2e}
*{box-sizing:border-box}
body{font-family:"Source Serif Pro",Georgia,"Times New Roman","Noto Serif SC",serif;
margin:0;background:var(--paper);color:var(--ink);line-height:1.55}
main{max-width:1080px;margin:auto;padding:34px 28px 60px}
h1{font-size:1.55rem;margin:0 0 4px;font-weight:600;letter-spacing:.2px}
h2{font-size:1.12rem;margin:44px 0 10px;font-weight:600;color:var(--accent)}
h2 .no{color:var(--muted);font-weight:400;margin-right:8px}
h3{font-size:.98rem;margin:20px 0 8px;font-weight:600}
.lead{color:var(--muted);margin:2px 0 14px;font-size:.94rem}
.meta{font-size:.86rem;color:var(--muted);border-top:1px solid var(--rule);
border-bottom:1px solid var(--rule);padding:7px 0;margin:14px 0}
.meta b{color:var(--ink);font-weight:600}
table{border-collapse:collapse;width:100%;background:var(--panel);font-size:.84rem;
font-family:"Segoe UI",system-ui,sans-serif}
thead th{border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);
padding:6px 8px;text-align:left;font-weight:600;background:none}
tbody td{border-bottom:1px solid var(--hair);padding:5px 8px;vertical-align:top}
tbody tr:last-child td{border-bottom:2px solid var(--ink)}
tr.fail td{background:#f9e9e9}tr.warn td{background:var(--warn-bg)}
.tabs{display:flex;flex-wrap:wrap;gap:0;border-bottom:2px solid var(--ink);margin-top:12px}
.tabs button{font-family:inherit;font-size:.88rem;background:none;border:none;
border-bottom:3px solid transparent;padding:8px 14px;cursor:pointer;color:var(--muted)}
.tabs button.on{color:var(--accent);border-bottom-color:var(--accent);font-weight:600}
.pane{display:none;padding:16px 0 4px}
.pane.on{display:block}
model-viewer{width:100%;height:520px;background:#f7f8f9;border:1px solid var(--hair)}
.sms-heatmap-title{text-align:center;font:500 1.05rem/1.35 "Segoe UI",system-ui,sans-serif;color:#111;margin:0 0 10px}
.sms-heatmap-title span{display:block;font-size:.9rem;font-weight:400;margin-top:2px}
.sms-heatmap-live{display:grid;grid-template-columns:minmax(0,1fr) 112px;gap:18px;align-items:stretch;background:#fff;border:1px solid var(--hair);padding:12px 18px}
.sms-heatmap-live model-viewer{height:560px;border:0;background:#fff}
.sms-static-followup{margin-top:22px;padding-top:18px;border-top:1px solid var(--hair)}
.sms-static-followup h3{text-align:center;font:600 1rem/1.35 "Segoe UI",system-ui,sans-serif;color:#24364d;margin:0 0 10px}
.sms-static-followup p{text-align:center;color:var(--muted);font-size:.82rem;margin:8px auto 0;max-width:900px}
.sms-colour-legend{display:grid;grid-template-columns:34px 30px 34px;align-items:stretch;height:430px;margin:auto 0;position:relative}
.sms-colour-bar{grid-column:1;width:30px;border:2px solid #111;background:linear-gradient(to top,#000080 0%,#0000ff 12.5%,#00ffff 37.5%,#80ff80 50%,#ffff00 62.5%,#ff0000 87.5%,#800000 100%)}
.sms-colour-ticks{grid-column:2;position:relative;font:12px/1 "Segoe UI",system-ui,sans-serif;color:#111}
.sms-colour-ticks span{position:absolute;left:0;transform:translateY(50%);white-space:nowrap}
.sms-colour-ticks span:before{content:"";display:inline-block;width:9px;border-top:2px solid #111;margin-right:5px;vertical-align:middle}
.sms-colour-label{grid-column:3;writing-mode:vertical-rl;transform:rotate(180deg);text-align:center;font:14px/1.2 "Segoe UI",system-ui,sans-serif;color:#111;padding-left:8px}
@media(max-width:760px){.sms-heatmap-live{grid-template-columns:1fr}.sms-colour-legend{height:300px;margin:0 auto}.sms-heatmap-live model-viewer{height:420px}}
.mapping-inspector{border:1px solid #cfd5de;background:#f4f6f8;padding:14px;box-shadow:0 8px 24px rgba(31,58,95,.08)}
.mapping-toolbar{display:flex;justify-content:space-between;gap:14px;align-items:flex-start;margin-bottom:12px}
.mapping-toolbar .title{font:600 .94rem/1.35 "Segoe UI",system-ui,sans-serif;color:var(--accent)}
.mapping-toolbar .sub{display:block;color:var(--muted);font-weight:400;font-size:.78rem;margin-top:2px}
.mapping-badges{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:6px}
.mapping-badge{font:600 .72rem/1.4 "Segoe UI",system-ui,sans-serif;padding:3px 8px;border-radius:11px;
border:1px solid #9baabd;background:#fff;color:#43566e;white-space:nowrap}
.mapping-lock-button{font:600 .72rem/1.4 "Segoe UI",system-ui,sans-serif;padding:3px 10px;border-radius:11px;
border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer}.mapping-lock-button:disabled{
border-color:#aeb7c2;background:#e7eaee;color:#7b8794;cursor:not-allowed}
.mapping-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.mapping-view{position:relative;min-width:0;border:1px solid #cbd2dc;background:#fff}
.mapping-view-head{display:flex;align-items:center;justify-content:space-between;padding:8px 10px;border-bottom:1px solid #d8dde5;
font:600 .82rem/1.3 "Segoe UI",system-ui,sans-serif;color:#24364d;background:#fafbfc}
.mapping-view-head span{font-size:.7rem;color:var(--muted);font-weight:400;letter-spacing:.2px}
.mapping-view model-viewer{height:450px;border:0;background:radial-gradient(circle at 50% 42%,#fff 0,#eef2f5 72%,#e1e6eb 100%)}
.mapping-tip{position:absolute;z-index:4;display:none;max-width:300px;pointer-events:none;
background:rgba(20,29,42,.96);color:#fff;padding:8px 10px;border-radius:4px;font:12px/1.45 "Segoe UI",system-ui,sans-serif;
box-shadow:0 3px 12px rgba(0,0,0,.2)}
.mapping-tip .tip-id{color:#7ed9df;font-weight:700}.mapping-tip .tip-help{color:#c5ced9;font-size:11px}
.mesh-hit-marker{width:15px;height:15px;border:3px solid #fff;border-radius:50%;background:#e53935;
box-shadow:0 0 0 2px #e53935,0 2px 8px rgba(0,0,0,.35);pointer-events:none}
.mapping-legend{display:flex;flex-wrap:wrap;gap:6px 12px;padding:9px 10px;border:1px solid #d5dae2;border-top:0;background:#fff;
font:11px/1.3 "Segoe UI",system-ui,sans-serif;color:#4d5968}
.mapping-legend span{white-space:nowrap}.mapping-legend i{display:inline-block;width:10px;height:10px;margin-right:4px;
vertical-align:-1px;border:1px solid rgba(0,0,0,.14)}
.mapping-readout{margin-top:12px;border:1px solid #cbd2dc;background:var(--panel);padding:11px 14px;
font-family:"Segoe UI",system-ui,sans-serif;font-size:.84rem}
.mapping-readout-head{display:flex;justify-content:space-between;gap:12px;border-bottom:1px solid var(--hair);padding-bottom:7px;margin-bottom:8px}
.mapping-readout-head b{color:var(--accent)}.mapping-readout-head span{color:var(--muted);font-size:.76rem}
.mapping-readout .hint{color:var(--muted)}
.mapping-readout dl{display:grid;grid-template-columns:155px 1fr;gap:3px 12px;margin:0}
.mapping-readout dt{color:var(--muted)}.mapping-readout dd{margin:0;word-break:break-word}
.mapping-readout .semantic{display:inline-block;padding:0 8px;border:1px solid var(--accent);border-radius:9px;color:var(--accent)}
.mapping-inspector.locked{border-color:#617d9e;box-shadow:0 0 0 2px rgba(31,58,95,.1)}
@media(max-width:760px){.mapping-toolbar{display:block}.mapping-badges{justify-content:flex-start;margin-top:8px}
.mapping-grid{grid-template-columns:1fr}.mapping-view model-viewer{height:410px}}
figure{margin:0}
figcaption{font-size:.84rem;color:var(--muted);margin-top:8px}
figcaption b{color:var(--ink)}
.pane img.fig{width:100%;background:#fff;border:1px solid var(--hair)}
.notice{display:none;border-left:4px solid var(--warn-edge);background:var(--warn-bg);
padding:10px 14px;font-size:.88rem;margin-bottom:12px}
body.file-mode .notice{display:block}
body.file-mode model-viewer{display:none}
body.file-mode .mapping-live{display:none}
.fallback{display:none}
body.file-mode .fallback{display:block}
.chat{margin:10px 0;max-height:520px;overflow-y:auto}
.turn{display:flex;margin:10px 0}
.turn .bubble{max-width:78%;padding:9px 14px;font-size:.86rem;border:1px solid var(--hair);
font-family:"Segoe UI",system-ui,sans-serif}
.turn.llm{justify-content:flex-start}
.turn.llm .bubble{background:var(--llm);border-color:#cfd9e8}
.turn.user{justify-content:flex-end}
.turn.user .bubble{background:#eef6ee;border-color:#bcd6bc}
.turn.tool .bubble{background:var(--tool)}
.turn.verdict .bubble{background:#eef6ee;border-color:#bcd6bc}
.turn.error .bubble{background:#f9e9e9;border-color:#e0b8b8}
.chatbar{display:flex;gap:10px;margin:12px 0}
.chatbar textarea{flex:1;font-family:"Segoe UI",system-ui,sans-serif;font-size:.9rem;
padding:8px 10px;border:1px solid var(--rule);resize:vertical;background:var(--panel)}
.chatbar button{font-family:inherit;font-size:.9rem;padding:0 22px;cursor:pointer;
background:var(--accent);color:#fff;border:none}
.chatbar button:disabled{background:var(--muted);cursor:wait}
dl.sheet{display:grid;grid-template-columns:auto 1fr;gap:4px 16px;font-size:.86rem;
font-family:"Segoe UI",system-ui,sans-serif;margin:10px 0}
dl.sheet dt{color:var(--muted);white-space:nowrap}
dl.sheet dd{margin:0}
h4{font-size:.9rem;margin:14px 0 6px}
p.src{font-size:.8rem;color:var(--muted);word-break:break-all}
.legend{font-size:.84rem;color:var(--muted);margin:8px 0}
.legend .sw{display:inline-block;width:12px;height:12px;vertical-align:-1px;margin:0 4px 0 10px;
border:1px solid var(--hair)}
.who{font-size:.74rem;color:var(--muted);margin-bottom:3px;letter-spacing:.4px;
text-transform:uppercase;font-family:"Segoe UI",system-ui,sans-serif}
.bubble pre{margin:6px 0 0;white-space:pre-wrap;word-break:break-all;background:none;
padding:0;font-size:.8rem;max-height:220px;overflow:auto}
.hit{border-left:3px solid var(--accent);padding:6px 12px;margin:8px 0;background:var(--panel);
border-top:1px solid var(--hair);border-bottom:1px solid var(--hair);font-size:.84rem;
font-family:"Segoe UI",system-ui,sans-serif}
.hit .src{color:var(--muted);font-size:.78rem}
.hit .kind{display:inline-block;font-size:.72rem;padding:0 8px;margin-right:8px;
border:1px solid var(--accent);color:var(--accent);border-radius:9px}
details{border:1px solid var(--hair);background:var(--panel);margin:10px 0;padding:8px 14px}
summary{cursor:pointer;font-weight:600;font-size:.9rem}
pre{background:#f6f7f8;padding:10px;overflow:auto;font-size:.8rem}
code{background:#f0f1f3;padding:1px 5px;font-size:.84em}
.boundary{border-left:4px solid var(--warn-edge);background:var(--warn-bg);
padding:12px 16px;margin:36px 0 0;font-size:.88rem}
a{color:var(--accent)}
.cases{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px;margin-top:16px}
.case-card{border:1px solid var(--hair);background:var(--panel)}
.case-card img{width:100%;display:block;border-bottom:1px solid var(--hair)}
.case-card .body{padding:10px 14px 12px}
.case-card h3{margin:0 0 6px;font-size:1rem}
.case-card dl{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:0;
font-size:.8rem;font-family:"Segoe UI",system-ui,sans-serif}
.case-card dt{color:var(--muted)}
.case-card dd{margin:0;text-align:right}
.tag{display:inline-block;font-size:.72rem;border:1px solid var(--accent);color:var(--accent);
padding:0 8px;border-radius:9px;margin-left:6px;vertical-align:2px}
.tag.off{border-color:var(--muted);color:var(--muted)}
"""

_TAB_JS = """
function showPane(group, id, btn){
  document.querySelectorAll('.pane[data-group="'+group+'"]').forEach(function(p){p.classList.remove('on');});
  document.querySelectorAll('.tabs[data-group="'+group+'"] button').forEach(function(b){b.classList.remove('on');});
  var pane = document.getElementById(id);
  pane.classList.add('on');
  btn.classList.add('on');
  pane.querySelectorAll('model-viewer[data-src]').forEach(function(v){
    if(!v.getAttribute('src')){ v.setAttribute('src', v.getAttribute('data-src')); }
  });
  initMappingInspectors(pane);
}
function escMapping(value){
  return String(value == null || value === '' ? '—' : value)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function mappedFace(value){ return String(value) === '-1' || value === '' ? '未映射' : value; }
function semanticLabel(value){
  var labels={unselected:'未选中',dimension:'尺寸',gdt:'GD&T',datum:'基准',
    gdt_and_datum:'GD&T + 基准',dimension_and_datum:'尺寸 + 基准',unmapped:'未映射'};
  return labels[value] || value;
}
function mappingDetails(record){
  var residual = record[4] === '' ? '—' : record[4] + ' mm';
  return '<div class="mapping-readout-head"><b>三角网格追溯详情</b><span>悬停实时查看 · 使用右上角按钮锁定</span></div><dl>'+
    '<dt>Surface Triangle ID</dt><dd><b>'+escMapping(record[0])+'</b></dd>'+
    '<dt>Owner Solid Element</dt><dd>'+escMapping(record[1])+'</dd>'+
    '<dt>AP242 Face ID</dt><dd>'+escMapping(mappedFace(record[2]))+'</dd>'+
    '<dt>QIF Face ID</dt><dd>'+escMapping(mappedFace(record[3]))+'</dd>'+
    '<dt>映射残差</dt><dd>'+escMapping(residual)+'</dd>'+
    '<dt>语义类别</dt><dd><span class="semantic">'+escMapping(semanticLabel(record[9]))+'</span></dd>'+
    '<dt>Feature IDs</dt><dd>'+escMapping(record[5])+'</dd>'+
    '<dt>Characteristic IDs</dt><dd>'+escMapping(record[6])+'</dd>'+
    '<dt>Characteristic Categories</dt><dd>'+escMapping(record[7])+'</dd>'+
    '<dt>Datum Labels</dt><dd>'+escMapping(record[8])+'</dd>'+
    '</dl>';
}
function initMappingInspectors(scope){
  var roots = scope.querySelectorAll('.mapping-inspector:not([data-ready])');
  roots.forEach(function(root){
    root.setAttribute('data-ready','1');
    var payloadNode = root.querySelector('script.mapping-payload');
    if(!payloadNode){ return; }
    var payload;
    try { payload = JSON.parse(payloadNode.textContent); } catch(_error) { return; }
    var readout = root.querySelector('.mapping-readout');
    var lockButton = root.querySelector('.mapping-lock-button');
    lockButton.addEventListener('click',function(){
      if(root.classList.contains('locked')){
        root.classList.remove('locked');
        root.querySelectorAll('.mesh-hit-marker').forEach(function(marker){marker.hidden=true;});
        root._mappingCurrent=null; lockButton.disabled=true; lockButton.textContent='锁定当前三角形';
        readout.innerHTML='<span class="hint">已解除锁定。将鼠标移到任一真实三角面上继续检查。</span>';
      }else if(root._mappingCurrent){
        var selected=root._mappingCurrent;
        root.classList.add('locked'); selected.marker.hidden=false; lockButton.textContent='解除锁定';
        readout.innerHTML='<div class="mapping-readout-head"><b>已锁定 Triangle '+
          escMapping(selected.record[0])+'</b><span>点击右上角“解除锁定”继续检查</span></div>'+mappingDetails(selected.record).replace(/^<div class="mapping-readout-head">.*?<\\/div>/,'');
      }
    });
    root.querySelectorAll('model-viewer.mapping-pick').forEach(function(viewer){
      var wrapper = viewer.closest('.mapping-view');
      var tip = wrapper.querySelector('.mapping-tip');
      var pending = null;
      var frame = 0;
      var marker = viewer.querySelector('.mesh-hit-marker');
      function inspect(event){
        if(root.classList.contains('locked')){ return; }
        if(typeof viewer.surfaceFromPoint !== 'function'){ return; }
        var surface = viewer.surfaceFromPoint(event.clientX,event.clientY);
        if(!surface){ tip.style.display='none'; marker.hidden=true; return; }
        var terms = surface.trim().split(/\\s+/);
        if(terms.length < 5){ tip.style.display='none'; marker.hidden=true; return; }
        var vertices = terms.slice(2,5).map(Number).sort(function(a,b){return a-b;});
        var rowIndex = payload.lookup[vertices.join('/')];
        if(rowIndex == null){ tip.style.display='none'; marker.hidden=true; return; }
        var record = payload.records[rowIndex];
        root._mappingCurrent={record:record,surface:surface,marker:marker,viewer:viewer};
        lockButton.disabled=false;
        if(typeof viewer.updateHotspot === 'function'){
          viewer.updateHotspot({name:'hotspot-triangle',surface:surface}); marker.hidden=false;
        }
        tip.innerHTML = '<span class="tip-id">Triangle '+escMapping(record[0])+'</span><br>AP242 Face: '+
          escMapping(mappedFace(record[2]))+' ｜ QIF Face: '+escMapping(mappedFace(record[3]))+
          '<br>PMI: '+escMapping(record[6] || record[7] || record[8] || '未赋予')+
          '<br><span class="tip-help">可用右上角按钮锁定当前记录</span>';
        var bounds = wrapper.getBoundingClientRect();
        tip.style.left = Math.min(event.clientX-bounds.left+12,Math.max(8,bounds.width-308))+'px';
        tip.style.display='block';
        tip.style.top = Math.min(Math.max(46,event.clientY-bounds.top+12),
          Math.max(46,bounds.height-tip.offsetHeight-8))+'px';
        readout.innerHTML = mappingDetails(record);
      }
      viewer.addEventListener('pointermove',function(event){
        pending=event;
        if(frame){ return; }
        frame=requestAnimationFrame(function(){ frame=0; if(pending){ inspect(pending); } });
      });
      viewer.addEventListener('pointerleave',function(){
        tip.style.display='none'; pending=null;
        if(!root.classList.contains('locked')){ marker.hidden=true; }
      });
    });
  });
}
if (location.protocol === 'file:') { document.body.classList.add('file-mode'); }
document.querySelectorAll('.tabs').forEach(function(bar){
  var first = bar.querySelector('button');
  if(first){ first.click(); }
});
"""


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _load(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mapping_hover_payload(case_dir: Path) -> dict[str, Any] | None:
    """Bake the triangle topology and CSV semantics needed for browser picking."""

    cache = case_dir / "solver_semantic_mesh.npz"
    table = case_dir / "pmi_to_solver_mesh.csv"
    if not cache.is_file() or not table.is_file():
        return None
    try:
        with np.load(cache, allow_pickle=False) as archive:
            triangles = np.asarray(archive["triangles"], dtype=np.int64)
        with table.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, KeyError, ValueError, csv.Error):
        return None
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(rows) != len(triangles):
        return None

    fields = [
        "SurfaceTriangle",
        "OwnerSolidElement",
        "AP242FaceId",
        "QIFFaceId",
        "ResidualMm",
        "FeatureIds",
        "CharacteristicIds",
        "CharacteristicCategories",
        "DatumLabels",
        "SemanticClass",
    ]
    lookup: dict[str, int] = {}
    records: list[list[str]] = []
    for index, (triangle, row) in enumerate(zip(triangles, rows)):
        key = "/".join(str(int(value)) for value in sorted(triangle.tolist()))
        if key in lookup:
            return None
        lookup[key] = index
        records.append([str(row.get(field) or "") for field in fields])
    return {
        "schema": "BIT-Triangle-Hover/1.0",
        "triangle_count": len(records),
        "lookup": lookup,
        "records": records,
    }


def _script_json(value: Any) -> str:
    """Serialize inline JSON without permitting an embedded script terminator."""

    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _mapping_wireframe_glb(case_dir: Path, source_name: str) -> str:
    """Create a review GLB with real glTF LINES for every unique triangle edge."""

    source = case_dir / source_name
    destination = case_dir / f"{source.stem}_wireframe.glb"
    if (
        destination.is_file()
        and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns
        and b'"noHit":true' in destination.read_bytes()
    ):
        return destination.name
    temporary = destination.with_suffix(".tmp.glb")
    try:
        loaded = trimesh.load(source, force="scene")
        meshes = [
            geometry.copy()
            for geometry in loaded.geometry.values()
            if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces)
        ]
        if len(meshes) != 1:
            return source_name
        surface = meshes[0]
        edges = trimesh.load_path(surface.vertices[surface.edges_unique])
        edges.colors = np.tile(
            np.asarray([18, 24, 33, 210], dtype=np.uint8),
            (len(edges.entities), 1),
        )
        # model-viewer copies glTF extras into Object3D.userData. Its picker
        # explicitly skips userData.noHit objects, so visible edge lines do not
        # mask the underlying triangle surface during hover inspection.
        edges.metadata["noHit"] = True
        scene = trimesh.Scene()
        scene.add_geometry(surface, node_name=f"{source.stem}_surface")
        scene.add_geometry(edges, node_name="true_triangle_edges")
        normalize_scene(scene)
        scene.export(temporary)
        temporary.replace(destination)
        return destination.name
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        temporary.unlink(missing_ok=True)
        return source_name


def _mapping_inspector(case_dir: Path) -> str | None:
    payload = _mapping_hover_payload(case_dir)
    required = ["qif_face_partition_mesh.glb", "pmi_datum_mapped_mesh.glb"]
    if payload is None or any(not (case_dir / name).is_file() for name in required):
        return None
    viewers = [
        (
            _mapping_wireframe_glb(case_dir, "qif_face_partition_mesh.glb"),
            "QIF Face 分区",
            "Face partition + true triangle edges",
        ),
        (
            _mapping_wireframe_glb(case_dir, "pmi_datum_mapped_mesh.glb"),
            "PMI / Datum 语义",
            "PMI semantics + true triangle edges",
        ),
    ]
    cards = []
    for source, title, subtitle in viewers:
        cards.append(
            '<div class="mapping-view"><div class="mapping-view-head"><b>'
            + _esc(title)
            + "</b><span>"
            + _esc(subtitle)
            + '</span></div><model-viewer class="mapping-pick" data-src="'
            + source
            + '" camera-controls enable-pan exposure="1.05" shadow-intensity="0.35" '
            + 'shadow-softness="0.8" interaction-prompt="none"><button class="mesh-hit-marker" '
            + 'slot="hotspot-triangle" data-position="0m 0m 0m" aria-label="当前三角形" hidden></button>'
            + '</model-viewer><div class="mapping-tip"></div></div>'
        )
    legend = (
        '<div class="mapping-legend"><b>右侧语义图例</b>'
        '<span><i style="background:#2d9fa8"></i>尺寸</span>'
        '<span><i style="background:#de9130"></i>GD&amp;T</span>'
        '<span><i style="background:#2660a8"></i>基准</span>'
        '<span><i style="background:#7c4b9c"></i>GD&amp;T + 基准</span>'
        '<span><i style="background:#308566"></i>尺寸 + 基准</span>'
        '<span><i style="background:#eceff2"></i>未选中</span>'
        '<span><i style="background:#bec2c7"></i>未映射</span></div>'
    )
    return (
        '<div class="mapping-inspector mapping-live">'
        '<div class="mapping-toolbar"><div class="title">PMI / QIF 三角网格映射审查器'
        '<span class="sub">双视图保留相同三角拓扑；深色线为真实唯一边，不是渲染贴图。</span></div>'
        '<div class="mapping-badges"><span class="mapping-badge">'
        + f'{int(payload["triangle_count"]):,} triangles</span>'
        '<span class="mapping-badge">Hover inspect</span><button type="button" class="mapping-lock-button" '
        'disabled>锁定当前三角形</button></div></div>'
        '<div class="mapping-grid">'
        + "".join(cards)
        + "</div>"
        + legend
        + '<div class="mapping-readout" aria-live="polite"><span class="hint">'
        '操作：左键拖动旋转 · 滚轮缩放 · 右键拖动平移 · 悬停读取映射 · 单击锁定三角形。</span></div>'
        '<script type="application/json" class="mapping-payload">'
        + _script_json(payload)
        + "</script></div>"
    )


def _table(headers: list[str], rows: list[list[Any]], row_classes: list[str] | None = None) -> str:
    head = "".join(f"<th>{_esc(item)}</th>" for item in headers)
    body = []
    for index, row in enumerate(rows):
        cls = f' class="{row_classes[index]}"' if row_classes and row_classes[index] else ""
        body.append(
            f"<tr{cls}>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
        )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


_FILE_MODE_NOTICE = (
    '<div class="notice">当前通过 file:// 直接打开，浏览器安全策略禁止加载三维模型。'
    "双击运行目录中的 <code>view_results.bat</code>（自动启动本地静态服务并打开浏览器）"
    "即可启用全部三维交互；下方展示的是预渲染图示。</div>"
)


def _step_tabs(case_dir: Path, asset_prefix: str) -> str:
    """One-at-a-time switchable panes for the key intermediate steps."""

    skin = _load(case_dir / "skin_model_shape.json") or {}
    contrast_glb = (
        "skin_model_shape_contrast.glb"
        if (case_dir / "skin_model_shape_contrast.glb").is_file()
        else "skin_model_shape.glb"
    )
    declared_paper_glb = Path(
        skin.get("paper_style_visualization") or "skin_model_shape_paper.glb"
    ).name
    paper_style_available = (case_dir / declared_paper_glb).is_file()
    primary_sms_glb = declared_paper_glb if paper_style_available else contrast_glb
    steps: list[dict[str, Any]] = [
        {
            "id": "mbd",
            "label": "① MBD 设计视图",
            "glb": "ap242_mbd_pmi.glb",
            "caption": "AP242 主模型与语义 PMI（设计权威视图）。着色区分 PMI/Datum 关联面。",
        },
        {
            "id": "aagnet",
            "label": "② AAGNet 加工特征",
            "glb": "aagnet_features.glb",
            "caption": "AAGNet 神经特征识别结果，按制造特征实例着色；实例须通过 QIF 计量语义门控方可进入 CAPP。",
        },
        {
            "id": "mapping",
            "label": "③ PMI/QIF 映射结果",
            "mapping_interactive": True,
            "image": "figures/mapped_mesh_result.png",
            "caption": (
                "可交互的跨标准语义映射：左侧按 QIF Face 分区，右侧按 PMI/Datum 语义类别着色；"
                "悬停任意三角形可读取 SurfaceTriangle、AP242/QIF Face、Feature、Characteristic、"
                "Datum、语义类别与映射残差，信息逐行源自 pmi_to_solver_mesh.csv。"
            ),
        },
        {
            "id": "smsheat",
            "label": "④ 预测 SMS（3D 偏差热力图）",
            "glb": primary_sms_glb,
            "fallback": "sms_deviation_heatmap.png",
            "interactive_heatmap": True,
            "caption": (
                "默认采用文献式表达：在名义三角网格上显示低频系统偏差幅值，取消几何夸张，"
                "因此色带连续而零件轮廓稳定；静态图在顶点间插值颜色并显式保留三角网格线。"
                "完整的系统+随机物理SMS仍保存在NPZ及详细GLB中，不参与本视图的美化处理。"
                if paper_style_available
                else "着色值沿网格边做图扩散，使颜色连续；该处理只改变显示颜色，"
                "不改变mesh几何、物理偏差或虚拟计量。"
            ),
        },
        {
            "id": "smsmap",
            "label": "⑤ SMS 局部形貌",
            "image": "skin_surface_topography.png",
            "caption": "代表性面 20×20 mm 局部形貌放大图（CAPP/LLM 工艺机理 + 空间相关 Gaussian-KL 残差）。",
        },
    ]
    figures_dir = case_dir / "figures"
    if figures_dir.is_dir():
        catalog = [
            ("case_evidence", "⑥ 证据总览图", "案例证据总览图（论文级图版）。"),
            (
                "association_cost_heatmap",
                "⑦ 关联热图",
                "AP242–QIF Face 关联代价矩阵：一个格子 = 一对候选 Face（越暗代价越低），"
                "青色空心方块 = 审计接受的关联；矩阵按格精确渲染，不做插值平滑。",
            ),
        ]
        # mapped_mesh_result is already promoted to step tab ③.
        known = {stem for stem, _, _ in catalog} | {"mapped_mesh_result"}
        extras = [
            (item.stem, item.stem, item.stem)
            for item in sorted(figures_dir.glob("*.png"))
            if item.stem not in known
        ]
        for stem, label, caption in list(catalog) + extras:
            steps.append(
                {
                    "id": f"fig_{stem}",
                    "label": label,
                    "image": f"figures/{stem}.png",
                    "caption": caption,
                }
            )

    buttons, panes = [], []
    contrast_scale = (
        skin.get("paper_style_colour_scale")
        if paper_style_available
        else skin.get("high_contrast_colour_scale")
    ) or {}
    bound_um = float(
        contrast_scale.get("display_bound_mm")
        or (skin.get("deviation_colour_scale") or {}).get("global_bound_mm")
        or 0.0
    ) * 1000.0
    contrast_gamma = float(contrast_scale.get("gamma") or (1.0 if paper_style_available else 0.55))
    magnifications = [
        float(item["visual_magnification"])
        for item in skin.get("face_metrics", [])
        if isinstance(item.get("visual_magnification"), (int, float))
    ]
    magnification = float(
        contrast_scale.get("display_visual_magnification")
        or (
            sorted(magnifications)[len(magnifications) // 2]
            if magnifications
            else 1.0
        )
    )
    number = 0
    for step in steps:
        glb = step.get("glb")
        image = step.get("image")
        mapping_interactive = bool(step.get("mapping_interactive"))
        interactive_heatmap = bool(step.get("interactive_heatmap"))
        if glb and not (case_dir / glb).is_file():
            continue
        if image and not (case_dir / image).is_file():
            continue
        number += 1
        pane_id = f"pane_{step['id']}"
        buttons.append(
            f'<button type="button" onclick="showPane(\'steps\', \'{pane_id}\', this)">'
            f"{_esc(step['label'])}</button>"
        )
        content = []
        if mapping_interactive:
            inspector = _mapping_inspector(case_dir)
            if inspector:
                content.append(_FILE_MODE_NOTICE)
                content.append(inspector)
                content.append(f'<img class="fig fallback" src="{image}" alt="mapping fallback">')
            else:
                content.append(f'<img class="fig" src="{image}" alt="mapping">')
        elif interactive_heatmap:
            content.append(_FILE_MODE_NOTICE)
            ticks = []
            for ratio in (1.0, 0.75, 0.5, 0.25, 0.0):
                bottom = (ratio**contrast_gamma) * 100.0 if ratio > 0 else 0.0
                value = bound_um * ratio
                ticks.append(
                    f'<span style="bottom:{bottom:.3f}%">{value:.1f}</span>'
                )
            sms_title_detail = (
                f'paper-style nominal mesh · low-frequency systematic deviation magnitude '
                f'(robust bound {bound_um:.1f} µm) · no geometry exaggeration'
                if paper_style_available
                else f'detailed mesh SMS · boundary-aware vertex colour blending · absolute deviation magnitude '
                f'(robust bound {bound_um:.1f} µm, display γ={contrast_gamma:g}) · '
                f'geometry exaggerated ×{magnification:g}'
            )
            content.append(
                '<div class="sms-heatmap-title">Predictive Skin Model Shape (prediction stage)'
                f'<span>{sms_title_detail}</span></div>'
                '<div class="sms-heatmap-live">'
                f'<model-viewer data-src="{glb}" camera-controls enable-pan '
                'camera-orbit="45deg 45deg auto" exposure="1.1" '
                'shadow-intensity="0.05" shadow-softness="1" interaction-prompt="none" '
                'tone-mapping="neutral"></model-viewer>'
                '<div class="sms-colour-legend"><div class="sms-colour-bar"></div>'
                f'<div class="sms-colour-ticks">{"".join(ticks)}</div>'
                '<div class="sms-colour-label">Deviation from nominal (µm)</div></div></div>'
            )
            fallback = step.get("fallback")
            if fallback and (case_dir / fallback).is_file():
                if paper_style_available:
                    content.append(
                        '<div class="sms-static-followup"><h3>文献式mesh单元偏差图（45°斜视）</h3>'
                        f'<img class="fig" src="{fallback}" alt="paper-style mesh-cell SMS heatmap">'
                        '<p>颜色表示低频系统偏差幅值；几何采用名义网格且不夸张。颜色在三角形顶点间'
                        '连续插值，同时保留网格边；这是在文献mesh-based表达上的平滑化适配。</p></div>'
                    )
                else:
                    content.append(
                        '<div class="sms-static-followup"><h3>静态详细mesh偏差幅值图（45°斜视）</h3>'
                        f'<img class="fig" src="{fallback}" alt="boundary-blended point-coloured SMS heatmap">'
                        '<p>蓝色表示偏差幅值较小，红色表示偏差幅值较大；着色值沿网格边做图扩散，'
                        '该显示处理不改变mesh几何、物理偏差或虚拟计量。</p></div>'
                    )
        elif glb:
            content.append(_FILE_MODE_NOTICE)
            content.append(
                f'<model-viewer data-src="{glb}" camera-controls exposure="0.9" '
                'shadow-intensity="0.6" interaction-prompt="none"></model-viewer>'
            )
            fallback = step.get("fallback")
            if fallback and (case_dir / fallback).is_file():
                content.append(f'<img class="fig fallback" src="{fallback}" alt="fallback">')
        if image and not mapping_interactive:
            content.append(f'<img class="fig" src="{image}" alt="{_esc(step["id"])}">')
        content.append(
            f'<figcaption><b>Fig. {number}</b> ｜ {_esc(step["caption"])}</figcaption>'
        )
        panes.append(
            f'<div class="pane" id="{pane_id}" data-group="steps"><figure>'
            + "".join(content)
            + "</figure></div>"
        )
    if not buttons:
        return "<p>本案例目录中没有可展示的中间步骤产物。</p>"
    return (
        f'<script type="module" src="{asset_prefix}model-viewer.min.js"></script>'
        f'<div class="tabs" data-group="steps">{"".join(buttons)}</div>'
        + "".join(panes)
    )


def _sms_section(case_dir: Path) -> str:
    """Human-readable Gaussian-KL SMS audit with complete per-face metrics."""

    skin = _load(case_dir / "skin_model_shape.json") or {}
    program = _load(case_dir / "sms_program.json") or {}
    error_program = _load(case_dir / "manufacturing_error_program.json") or {}
    selfcheck = _load(case_dir / "sms_selfconsistency.json") or {}
    method = skin.get("method") or {}
    metrics = list(skin.get("face_metrics") or [])
    mesh_audit = skin.get("mesh_audit") or {}
    solver_counts: dict[str, int] = {}
    correlations: list[float] = []
    retained_modes: set[int] = set()
    for item in metrics:
        audit = (item.get("spatial_random_field") or {}).get("gaussian_kl") or {}
        solver = str(audit.get("solver") or "unreported")
        solver_counts[solver] = solver_counts.get(solver, 0) + 1
        if isinstance(audit.get("correlation_length_mm"), (int, float)):
            correlations.append(float(audit["correlation_length_mm"]))
        if isinstance(audit.get("retained_mode_count"), (int, float)):
            retained_modes.add(int(audit["retained_mode_count"]))

    solver_labels = {
        "exact_dense_eigendecomposition": "精确稠密 KL",
        "landmark_nystrom_kl_approximation": "地标 Nyström KL",
        "not_used_zero_stochastic_weight": "随机分量权重为零",
        "unreported": "未记录",
    }
    solver_text = "；".join(
        f"{solver_labels.get(key, key)}：{value} 面"
        for key, value in sorted(solver_counts.items())
    ) or "—"
    peaks = [float(item["predicted_peak_mm"]) for item in metrics if isinstance(item.get("predicted_peak_mm"), (int, float))]
    valleys = [float(item["predicted_valley_mm"]) for item in metrics if isinstance(item.get("predicted_valley_mm"), (int, float))]
    colour_scale = skin.get("deviation_colour_scale") or {}
    summary_rows = [
        ["SMS / 推理程序 schema", f"{skin.get('schema', '—')} / {program.get('schema', '—')}"],
        ["数值引擎", program.get("numerical_engine") or method.get("gaussian_kl_convention") or "—"],
        ["LLM SMS 推理来源", program.get("reasoning_source") or method.get("sms_reasoning_source") or "—"],
        ["参与生成的表面", len(metrics)],
        ["KL 求解路径", solver_text],
        ["保留模态数", ", ".join(str(value) for value in sorted(retained_modes)) or "—"],
        ["相关长度范围 (mm)", f"{min(correlations):.4g} – {max(correlations):.4g}" if correlations else "—"],
        ["物理偏差范围 (µm)", f"{min(valleys) * 1000:.4g} – {max(peaks) * 1000:.4g}" if peaks and valleys else "—"],
        ["全零件色标边界 (µm)", round(float(colour_scale.get("global_bound_mm") or 0.0) * 1000.0, 6)],
        ["SMS 载体", mesh_audit.get("source_role") or "—"],
        ["输入 / 细化三角形", f"{mesh_audit.get('input_triangle_count', '—')} / {mesh_audit.get('refined_triangle_count', '—')}"],
        ["目标最大边长 (mm)", mesh_audit.get("target_max_edge_mm") or "—"],
        ["自洽性检查", selfcheck.get("status") or "—"],
        ["制造误差程序", error_program.get("schema") or "—"],
        ["CAPP覆盖Face", (error_program.get("coverage_summary") or {}).get("capp_covered_face_count", "—")],
        ["几何匹配补全的对置平面", (error_program.get("coverage_summary") or {}).get("geometry_inferred_companion_face_count", 0)],
        ["未覆盖Face（不再默认精铣）", (error_program.get("coverage_summary") or {}).get("uncovered_face_count", "—")],
    ]

    face_rows = []
    for item in sorted(metrics, key=lambda value: int(value.get("face_id", -1))):
        audit = (item.get("spatial_random_field") or {}).get("gaussian_kl") or {}
        face_rows.append(
            [
                item.get("face_id"),
                item.get("process"),
                round(float(item.get("predicted_peak_to_valley_mm") or 0.0) * 1000.0, 6),
                round(float(item.get("rms_mm") or 0.0) * 1000.0, 6),
                audit.get("correlation_length_mm"),
                audit.get("retained_mode_count"),
                solver_labels.get(str(audit.get("solver")), audit.get("solver")),
                item.get("carrier_triangle_count"),
            ]
        )

    artifacts = [
        ("skin_model_shape_contrast.glb", "高对比绝对偏差 SMS（交互GLB）"),
        ("skin_model_shape_paper.glb", "文献式系统偏差场（交互GLB）"),
        ("skin_model_shape.glb", "交互式放大 SMS（GLB）"),
        ("sms_deviation_heatmap.png", "全零件偏差热力图"),
        ("skin_surface_topography.png", "局部表面形貌"),
        ("skin_model_shape.json", "SMS 完整审计 JSON"),
        ("sms_program.json", "LLM/RAG SMS 机理程序"),
        ("manufacturing_error_program.json", "机床/刀具/Setup制造误差程序"),
        ("sms_physical_surface.npz", "物理尺度顶点、法向、偏差与拓扑 NPZ"),
        ("sms_selfconsistency.json", "SMS 自洽性检查"),
        ("virtual_metrology.json", "新版 SMS 虚拟计量"),
        ("tolerance_feedback.json", "面向制造的公差反馈"),
        ("sms_tolerance_closure.json", "公差闭环与重算历史"),
        ("capp_closed_loop_plan.json", "闭环修订CAPP"),
    ]
    links = " · ".join(
        f'<a href="{_esc(name)}" download>{_esc(label)}</a>'
        for name, label in artifacts
        if (case_dir / name).is_file()
    )
    face_table = _table(
        ["Face", "工艺", "P-V (µm)", "RMS (µm)", "相关长度 (mm)", "KL 模态", "求解路径", "载体三角形"],
        face_rows,
    ) if face_rows else "<p>没有可用的逐面 SMS 指标。</p>"
    return (
        "<p class='lead'>网页展示的是逐CAPP工序传播的物理尺度预测 SMS：系统分量由Setup共享小位移、"
        "机床低阶误差和工艺刀纹降阶模型构成，随机分量采用平方指数高斯KL场。未被CAPP覆盖的Face"
        "保留名义载体，不再自动伪装为精铣面。GLB为可视放大，计量使用NPZ中的未放大物理顶点。</p>"
        + _table(["Gaussian-KL SMS 审计项", "值"], summary_rows)
        + f"<p class='src'>{links}</p>"
        + "<details><summary>展开全部逐面 Gaussian-KL / SMS 指标</summary>"
        + face_table
        + "</details>"
    )


def _retrieval_panel(capp: dict[str, Any] | None) -> str:
    hits = (capp or {}).get("rag_hits") or []
    if not hits:
        return "<p>该运行未记录检索命中（no_rag 消融臂或检索被禁用）。</p>"
    blocks = []
    for hit in hits:
        kind = str(hit.get("kind") or "doc")
        label = "KG 子图路径" if kind == "kg" else "文档片段"
        blocks.append(
            f'<div class="hit"><span class="kind">{_esc(label)}</span>'
            f'<span class="src">{_esc(hit.get("source"))} · 相关度 {_esc(hit.get("score"))}</span>'
            f"<div>{_esc(str(hit.get('content'))[:420])}</div></div>"
        )
    return (
        f"<p>注入 LLM 上下文的本地检索命中共 {len(hits)} 条"
        "（bge-m3 稠密检索 + 特征/工艺/材料条件化 KG 一跳子图）：</p>"
        + "".join(blocks)
    )


def _operation_card(op: dict[str, Any]) -> str:
    """Per-operation process sheet (工序卡) rendered from audited plan fields."""

    machine = op.get("machine") or {}
    tool = op.get("tool") or {}
    params = op.get("parameter_window") or {}
    capability = op.get("capability") or {}
    pmi_rows = [
        [
            item.get("pmi_id"),
            item.get("source_standard"),
            item.get("ap242_type"),
            item.get("raw_text"),
        ]
        for item in (op.get("pmi_to_guarantee") or [])
    ]
    parts: list[str] = []
    parts.append(
        "<dl class='sheet'>"
        f"<dt>装夹 / 工位</dt><dd>{_esc(op.get('setup_id'))}"
        + (
            f"（前置工序：{_esc(op.get('predecessor_operations'))}）"
            if op.get("predecessor_operations")
            else "（无前置约束）"
        )
        + "</dd>"
        f"<dt>机床</dt><dd>{_esc(machine.get('name'))} <code>{_esc(machine.get('id'))}</code>"
        f" · 状态：{_esc(machine.get('selection_status'))}</dd>"
        f"<dt>刀具族</dt><dd>{_esc(tool.get('name'))} <code>{_esc(tool.get('id'))}</code>"
        f" · 状态：{_esc(tool.get('selection_status'))}"
        + (
            f"<br>选型待定字段：{_esc('、'.join(str(item) for item in tool.get('selection_fields') or []))}"
            if tool.get("selection_fields")
            else ""
        )
        + "</dd>"
        f"<dt>工序目的</dt><dd>{_esc(capability.get('purpose'))}</dd>"
        f"<dt>表面风险</dt><dd>{_esc(capability.get('surface_risk'))}</dd>"
        f"<dt>检测方法</dt><dd>{_esc(op.get('inspection'))}</dd>"
        f"<dt>验证状态</dt><dd>{_esc(op.get('verification_status'))}</dd>"
        "</dl>"
    )
    if params:
        parts.append("<h4>切削参数窗口（文献/厂商手册窗口，非已验证程序单）</h4>")
        parts.append(_table(["参数", "推荐窗口"], [[key, value] for key, value in params.items()]))
        source = op.get("parameter_source")
        if source:
            parts.append(
                f"<p class='src'>参数来源：<a href='{_esc(source)}' target='_blank'>{_esc(source)}</a></p>"
            )
    if pmi_rows:
        parts.append("<h4>本工序需保证的 PMI / QIF 特性（原文）</h4>")
        parts.append(_table(["ID", "来源标准", "类型", "原文"], pmi_rows))
    return (
        f"<details><summary>工序 {_esc(op.get('operation_no'))} · {_esc(op.get('operation'))}"
        f" · {_esc(op.get('feature_id'))} · 工序卡</summary>{''.join(parts)}</details>"
    )


def _capp_section(capp: dict[str, Any] | None) -> str:
    if not capp:
        return "<p>无 CAPP 产物。</p>"
    rows = []
    for op in capp.get("operations", []):
        trace = op.get("traceability") or {}
        provenance = ", ".join(
            list(trace.get("ap242_pmi_ids") or [])[:4]
            + list(trace.get("qif_characteristic_ids") or trace.get("qif_requirement_ids") or [])[:4]
        )
        rows.append(
            [
                op.get("operation_no"),
                op.get("operation"),
                op.get("feature_id"),
                op.get("process_id"),
                (op.get("machine") or {}).get("id"),
                (op.get("tool") or {}).get("id"),
                provenance or "—",
            ]
        )
    table = _table(
        ["工序", "名称", "特征", "工艺", "机床", "刀具族", "溯源 ID（AP242 PMI / QIF 特性）"],
        rows,
    )
    cards = "".join(_operation_card(op) for op in capp.get("operations", []))
    cards_intro = (
        "<h3>逐工序工序卡（点击展开）</h3>"
        "<p class='lead'>每张工序卡给出装夹与前置约束、机床与刀具族选型状态、切削参数窗口及来源、"
        "本工序需保证的 PMI/QIF 特性原文、检测方法与验证状态。机床与参数为研究基线："
        "机床是候选（未做产能核验），参数是手册窗口而非已验证 NC 程序，正式投产需工艺工程师批准。</p>"
    )
    return table + cards_intro + cards


def _chat_section(case_id: str) -> str:
    """Interactive LLM Q&A box, powered by the local results server."""

    return f"""
<p class="lead">在此就本案例的工艺路线提问或提出修改要求（例如：“把工序 30 改用车削，给出修改后的路线”，
“为什么 MF-044 选精铣而不是磨削？”）。回答由本地服务调用 LLM 生成，基于本案例的审计产物与本地 KG/RAG 检索；
<b>修改建议未经硬校验与约束审计，重跑受约束管线后才是正式路线。</b></p>
<div class="chat" id="chatlog" data-case="{_esc(case_id)}"></div>
<div class="chatbar">
<textarea id="chatinput" rows="2" placeholder="输入问题或修改要求…（Ctrl+Enter 发送）"></textarea>
<button type="button" id="chatsend" onclick="sendChat()">发送</button>
</div>
<div class="notice" id="chatoffline" style="display:none">问答服务未连接：请通过
<code>view_results.bat</code> 启动本地结果服务（含 LLM 问答代理）后再使用；直接以 file:// 打开或用
纯静态服务器时，此输入框不可用，页面其余内容不受影响。</div>
"""


_CHAT_JS = """
var chatHistory = [];
function chatBubble(role, who, text){
  var log = document.getElementById('chatlog');
  var turn = document.createElement('div'); turn.className = 'turn ' + role;
  var bubble = document.createElement('div'); bubble.className = 'bubble';
  var whoEl = document.createElement('div'); whoEl.className = 'who'; whoEl.textContent = who;
  var body = document.createElement('div'); body.style.whiteSpace = 'pre-wrap'; body.textContent = text;
  bubble.appendChild(whoEl); bubble.appendChild(body); turn.appendChild(bubble); log.appendChild(turn);
  log.scrollTop = log.scrollHeight;
  return body;
}
function chatHits(hits){
  if(!hits || !hits.length){ return; }
  var log = document.getElementById('chatlog');
  var wrap = document.createElement('div');
  hits.forEach(function(hit){
    var div = document.createElement('div'); div.className = 'hit';
    var kind = document.createElement('span'); kind.className = 'kind';
    kind.textContent = (hit.kind === 'kg') ? 'KG 子图路径' : '文档片段';
    var src = document.createElement('span'); src.className = 'src';
    src.textContent = (hit.source || '') + ' · 相关度 ' + (hit.score != null ? hit.score : '');
    var content = document.createElement('div'); content.textContent = String(hit.content || '').slice(0, 320);
    div.appendChild(kind); div.appendChild(src); div.appendChild(content); wrap.appendChild(div);
  });
  var turn = document.createElement('div'); turn.className = 'turn tool';
  var bubble = document.createElement('div'); bubble.className = 'bubble';
  var who = document.createElement('div'); who.className = 'who'; who.textContent = '本轮注入的 KG/RAG 检索片段';
  bubble.appendChild(who); bubble.appendChild(wrap); turn.appendChild(bubble); log.appendChild(turn);
}
function sendChat(){
  var input = document.getElementById('chatinput');
  var button = document.getElementById('chatsend');
  var question = input.value.trim();
  if(!question){ return; }
  var caseId = document.getElementById('chatlog').getAttribute('data-case');
  chatBubble('user', '用户', question);
  chatHistory.push({role:'user', content:question});
  input.value = ''; button.disabled = true; button.textContent = '推理中…';
  fetch('/api/chat', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({case_id:caseId, question:question, history:chatHistory.slice(0,-1)})
  }).then(function(response){ return response.json().then(function(data){ return {ok:response.ok, data:data}; }); })
  .then(function(result){
    if(!result.ok){
      chatBubble('error', '服务错误', result.data.error || ('HTTP 错误'));
      return;
    }
    chatHits(result.data.hits);
    var provider = result.data.provider || {};
    var who = 'LLM' + (provider.model ? (' · ' + provider.provider + ' / ' + provider.model) : '');
    chatBubble('llm', who, result.data.answer);
    chatBubble('tool', '边界声明', result.data.disclaimer || '');
    chatHistory.push({role:'assistant', content:result.data.answer});
  }).catch(function(){
    document.getElementById('chatoffline').style.display = 'block';
    chatBubble('error', '连接失败', '无法访问 /api/chat —— 请用 view_results.bat 启动本地结果服务。');
  }).finally(function(){
    button.disabled = false; button.textContent = '发送';
  });
}
document.getElementById('chatinput').addEventListener('keydown', function(event){
  if(event.ctrlKey && event.key === 'Enter'){ sendChat(); }
});
"""


def _metrology_section(
    vm: dict[str, Any] | None,
    feedback: dict[str, Any] | None,
    closure: dict[str, Any] | None = None,
) -> str:
    parts = [
        "<p class='lead'>虚拟计量在预测 Skin Model Shape 上模拟三坐标测量：按各特性（直径、"
        "圆柱度、平面度、位置度…）的评定算法拟合预测表面，得到“如果按此工艺加工、按此策略测量，"
        "会测出什么值”。它把公差要求（设计端）与预测形貌（制造端）闭环起来，是预测而非实测。</p>"
    ]
    if vm:
        summary = vm.get("summary", {})
        parts.append(
            _table(["虚拟计量指标", "值"], [[key, value] for key, value in summary.items()])
        )
    if feedback:
        rows, classes = [], []
        for row in feedback.get("characteristics", []):
            risk = str(row.get("risk", ""))
            rows.append(
                [
                    row.get("characteristic_id"),
                    row.get("characteristic_type"),
                    row.get("tolerance_mm"),
                    row.get("predicted_value_mm"),
                    row.get("tolerance_utilization"),
                    row.get("conformance_rate"),
                    risk,
                ]
            )
            classes.append("fail" if "high" in risk else ("warn" if "medium" in risk else ""))
        parts.append("<h3>特性级公差风险</h3>")
        parts.append(
            "<p class='legend'>利用率 = 预测值 ÷ 公差带宽（&gt;1 表示预测超差）；"
            "预测合格率 = 蒙特卡洛重采样中满足公差的比例。行底色："
            "<span class='sw' style='background:#f9e9e9'></span>红 = 高风险（预测超差或逼近公差限，"
            "该特性对应的工艺/公差需要优先复核）；"
            "<span class='sw' style='background:var(--warn-bg)'></span>黄 = 中风险；无底色 = 低风险。</p>"
        )
        parts.append(
            _table(
                ["特性", "类型", "公差 mm", "预测值 mm", "利用率", "预测合格率", "风险"],
                rows,
                classes,
            )
        )
    if closure:
        parts.append("<h3>CAPP—SMS—GPS公差重算闭环</h3>")
        parts.append(
            "<p class='legend'>超差实例不会被删除；系统保存失败迭代，修改的是制造参数/资源的"
            "研究性反事实方案，原始AP242/QIF设计公差始终锁定。</p>"
        )
        summary_rows = [
            ["最终状态", closure.get("status")],
            ["执行迭代数", closure.get("iterations_executed")],
            ["目标合格率", closure.get("target_conformance_rate")],
            ["设计公差被修改", closure.get("design_tolerances_modified")],
            ["失败迭代归档", closure.get("failed_iterations_retained_under")],
        ]
        parts.append(_table(["闭环项", "值"], summary_rows))
        iteration_rows, iteration_classes = [], []
        for item in closure.get("history", []):
            decision = item.get("decision") or {}
            vm_summary = item.get("virtual_metrology_summary") or {}
            revision = item.get("revision") or {}
            status = str(decision.get("status") or "")
            iteration_rows.append(
                [
                    item.get("iteration"),
                    status,
                    vm_summary.get("min_conformance_rate"),
                    vm_summary.get("all_characteristics_conformant_rate"),
                    vm_summary.get("max_predicted_utilization"),
                    ", ".join(decision.get("violating_characteristic_ids") or []) or "—",
                    ", ".join(str(v) for v in revision.get("target_face_ids", [])) or "—",
                ]
            )
            iteration_classes.append(
                "fail" if decision.get("resimulation_required") else ("warn" if "conditional" in status or "blocked" in status else "")
            )
        if iteration_rows:
            parts.append(
                _table(
                    ["迭代", "判定", "最小特性合格率", "全部特性同时合格率", "最大利用率", "触发特性", "修订Face"],
                    iteration_rows,
                    iteration_classes,
                )
            )
    return "".join(parts) or "<p>无虚拟计量产物。</p>"


def _audit_tables_section(case_dir: Path) -> str:
    manifest = _load(case_dir / "run_manifest.json") or {}
    gating = _load(case_dir / "qif_metrology_gating.json") or {}
    blocks = []

    blocks.append(
        "<p class='lead'>本节是流水线的“质检出口”：确定性约束审计对 LLM 提交的工艺路线逐项复核"
        "（PMI 覆盖、工序先后约束、资源可用性、参数来源），QIF 计量语义门控用 QIF 检测规划中的"
        "解析几何（如圆柱直径、轴向）交叉验证识别出的制造特征——两者都不信任 LLM 或神经网络的输出，"
        "任何未通过项都会被如实标出（红 = 未通过，黄 = 警告）。</p>"
    )
    audit = manifest.get("constraint_audit", {})
    check_rows, check_classes = [], []
    for check in audit.get("checks", []):
        status = str(check.get("status"))
        check_rows.append([check.get("check_id"), status, check.get("message")])
        check_classes.append("fail" if status == "fail" else ("warn" if status == "warn" else ""))
    blocks.append(f"<h3>确定性约束审计（状态：{_esc(audit.get('status'))}）</h3>")
    blocks.append(_table(["检查项", "状态", "说明"], check_rows, check_classes))

    counts = gating.get("gate_status_counts") or {}
    if counts:
        blocks.append(f"<h3>QIF 计量语义门控（状态：{_esc(gating.get('status'))}）</h3>")
        blocks.append(_table(["门控结果", "MF 数"], [[key, value] for key, value in counts.items()]))
        if gating.get("demoted_manufacturing_feature_ids"):
            blocks.append(
                f"<p>被降级的制造特征：{_esc(gating.get('demoted_manufacturing_feature_ids'))}</p>"
            )
    return "".join(blocks)


def _provenance_note() -> str:
    return (
        "<p>本页中每个 <code>PMI-*</code> / <code>QC-*</code> / <code>Face-*</code> ID 均可溯源："
        "AP242 PMI ID 对应 <code>ap242_mbd_semantics.json</code> 中记录的 STEP 实体号"
        "（可在 <code>source_ap242.stp</code> 中按 <code>#entity</code> 检索），"
        "QIF 特性 ID 对应 <code>source_qif.qif</code> XML 中的 <code>id</code> 属性；"
        "PMI→三角形归属见 <code>pmi_to_solver_mesh.csv</code>。"
        "传给 LLM 的证据卡（<code>feature_evidence_cards.json</code>）逐条携带这些源 ID，"
        "LLM 决策中的 <code>evidence_ids</code> 与工艺表溯源列即来自该链路。</p>"
    )


def write_case_page(case_dir: Path, asset_prefix: str = "../../assets/") -> Path:
    """Generate the standalone academic-style audit page for one case."""

    manifest = _load(case_dir / "run_manifest.json") or {}
    capp = _load(case_dir / "capp_plan.json")
    vm = _load(case_dir / "virtual_metrology.json")
    feedback = _load(case_dir / "tolerance_feedback.json")
    closure = _load(case_dir / "sms_tolerance_closure.json")

    case_id = manifest.get("case_id", case_dir.name)
    llm_exec = manifest.get("llm_execution", {})
    llm_ok = bool(llm_exec.get("capp_llm_used"))
    llm_tag = (
        '<span class="tag">LLM 推理</span>'
        if llm_ok
        else '<span class="tag off">确定性回退</span>'
    )
    ablation = manifest.get("ablation")
    meta = (
        f"输入模式 <b>{_esc(manifest.get('input_mode'))}</b> · "
        f"能力等级 <b>{_esc(manifest.get('capability_mode'))}</b> · "
        f"CAPP 模式 <b>{_esc(llm_exec.get('capp_selection'))}</b> · "
        f"工具调用 <b>{_esc(llm_exec.get('capp_tool_call_count'))}</b> 次 · "
        f"版本 <b>{_esc(manifest.get('project_version'))}</b>"
        + (f" · 消融 <b>{_esc(ablation)}</b>" if ablation else "")
    )

    document = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(case_id)} · 证据链结果页</title><style>{_STYLE}</style></head><body><main>
<p class="lead"><a href="../../index.html">← 返回基准总览</a></p>
<h1>{_esc(case_id)}{llm_tag}</h1>
<p class="lead">STEP AP242 / QIF数字线程 → 计量语义门控特征识别 → 受约束LLM工艺推理 → 机床/刀具/Setup误差程序 → 逐工序Skin Model Shape → GPS虚拟计量 → CAPP反馈重算闭环。本页全部内容由已审计的运行产物在生成期烘焙，静态可分发。</p>
<div class="meta">{meta}</div>

<h2><span class="no">1</span>关键中间步骤（点击切换）</h2>
{_step_tabs(case_dir, asset_prefix)}

<h2><span class="no">2</span>Gaussian-KL Skin Model Shape 完整审计</h2>
{_sms_section(case_dir)}

<h2><span class="no">3</span>CAPP 工艺路线（含逐工序溯源与工序卡）</h2>
{_capp_section(capp)}

<h2><span class="no">4</span>检索支撑（注入 LLM 的 KG/RAG 证据）</h2>
{_retrieval_panel(capp)}

<h2><span class="no">5</span>工艺问答与修改（LLM 在线）</h2>
{_chat_section(case_id)}

<h2><span class="no">6</span>虚拟计量闭环指标</h2>
{_metrology_section(vm, feedback, closure)}

<h2><span class="no">7</span>审计与门控</h2>
{_audit_tables_section(case_dir)}

<h2><span class="no">8</span>溯源说明</h2>
{_provenance_note()}

<div class="boundary"><strong>证据边界：</strong>SMS 与虚拟计量结果是预测，不是实测验证；QIF MBD 不含生产测量结果；CAPP 是需工艺工程师批准的研究基线；LLM 使用状态逐案例如实报告；问答框的修改建议未经审计。</div>
</main><script>{_TAB_JS}</script><script>{_CHAT_JS}</script></body></html>"""
    destination = case_dir / "case.html"
    destination.write_text(document, encoding="utf-8")
    return destination


def _write_index(run_dir: Path) -> Path | None:
    summary = _load(run_dir / "benchmark_summary.json") or _load(
        run_dir / "benchmark_progress.json"
    )
    if not summary:
        return None
    metrics_report = _load(run_dir / "run_metrics.json") or {}
    validation = _load(run_dir / "validation_report.json") or {}
    validation_rows = [
        ["整体验证状态", validation.get("status") or "尚未生成"],
        ["已验证案例", len(validation.get("cases") or [])],
        ["验证失败", len(validation.get("failures") or [])],
        ["审计警告", len(validation.get("warnings") or [])],
        ["自动指标案例", metrics_report.get("case_count") or 0],
        ["真实 LLM CAPP 案例", metrics_report.get("llm_capp_case_count") or 0],
        ["公差利用率 > 1 项", metrics_report.get("utilization_over_1_total") or 0],
        ["QIF gate 降级项", metrics_report.get("qif_gate_demoted_total") or 0],
    ]
    root_artifacts = [
        ("benchmark_summary.json", "基准总汇 JSON"),
        ("benchmark_summary.csv", "基准总汇 CSV"),
        ("run_metrics.json", "自动评价指标"),
        ("validation_report.json", "完整性验证报告"),
        ("sms_web_integration_report.json", "SMS 网页合并报告"),
        ("figures/integrated_technical_route.pdf", "总技术路线 PDF"),
        ("figures/five_case_benchmark.pdf", "闭环基准图 PDF"),
    ]
    root_links = " · ".join(
        f'<a href="{_esc(name)}" download>{_esc(label)}</a>'
        for name, label in root_artifacts
        if (run_dir / name).is_file()
    )
    rows = [row for row in summary.get("cases", []) if row.get("status") == "completed"]
    cards = []
    sms_rows = []
    for row in rows:
        case = _esc(row.get("case_id"))
        llm_ok = bool(row.get("capp_llm_used"))
        tag = (
            '<span class="tag">LLM</span>' if llm_ok else '<span class="tag off">回退</span>'
        )
        thumb = f"cases/{case}/figures/mapped_mesh_result.png"
        util = row.get("max_tolerance_utilization")
        util_text = f"{util:.3f}" if isinstance(util, (int, float)) else "—"
        conf = row.get("virtual_metrology_min_conformance_rate")
        conf_text = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
        cards.append(
            f"""<div class="case-card">
<a href="cases/{case}/case.html"><img src="{thumb}" alt="{case}" loading="lazy"></a>
<div class="body"><h3><a href="cases/{case}/case.html">{case}</a>{tag}</h3>
<dl>
<dt>输入模式</dt><dd>{_esc(row.get('input_mode'))}</dd>
<dt>CAPP 工序</dt><dd>{_esc(row.get('operation_count'))}</dd>
<dt>公差利用率 max</dt><dd>{util_text}</dd>
<dt>虚拟计量最低合格率</dt><dd>{conf_text}</dd>
<dt>运行时长</dt><dd>{_esc(round(float(row.get('runtime_seconds') or 0)))} s</dd>
</dl></div></div>"""
        )
        skin = _load(run_dir / "cases" / str(row.get("case_id")) / "skin_model_shape.json") or {}
        metrics = list(skin.get("face_metrics") or [])
        exact = sum(
            ((item.get("spatial_random_field") or {}).get("gaussian_kl") or {}).get("solver")
            == "exact_dense_eigendecomposition"
            for item in metrics
        )
        nystrom = sum(
            ((item.get("spatial_random_field") or {}).get("gaussian_kl") or {}).get("solver")
            == "landmark_nystrom_kl_approximation"
            for item in metrics
        )
        peaks = [float(item["predicted_peak_mm"]) for item in metrics if isinstance(item.get("predicted_peak_mm"), (int, float))]
        valleys = [float(item["predicted_valley_mm"]) for item in metrics if isinstance(item.get("predicted_valley_mm"), (int, float))]
        sms_rows.append(
            [
                case,
                skin.get("schema") or "—",
                len(metrics),
                exact,
                nystrom,
                (skin.get("mesh_audit") or {}).get("refined_triangle_count") or "—",
                round((max(peaks) - min(valleys)) * 1000.0, 6) if peaks and valleys else "—",
            ]
        )
    llm_cases = sum(1 for row in rows if row.get("capp_llm_used"))
    document = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AP242–QIF 制造推理基准 · 结果浏览器</title><style>{_STYLE}</style></head><body><main>
<h1>AP242–QIF 制造推理基准结果</h1>
<p class="lead">NIST MBE PMI 目录 {len(rows)} 个案例；其中 {llm_cases} 个案例为真实 LLM 工具调用推理。
点击案例进入结果页：关键中间步骤（MBD / AAGNet 特征 / PMI 映射网格 / Gaussian-KL 预测 SMS）以标签页切换展示，
CAPP 工艺表附逐工序工序卡，其后配有 LLM 在线问答框（可提问或请求修改工艺），所有 ID 可溯源至 STEP/QIF 源文件。</p>
<div class="notice">当前通过 file:// 直接打开，三维交互与 LLM 问答被浏览器安全策略禁用。
双击本目录中的 <code>view_results.bat</code> 可一键启动完整浏览器（含问答服务）。</div>
<h2><span class="no">1</span>Gaussian-KL Skin Model Shape 集成状态</h2>
<p class="lead">下表直接读取 {len(rows)} 个案例的新版 SMS 审计产物。每个案例页进一步展示交互式三维 SMS、全零件偏差热图、局部形貌、完整逐面 KL 参数、物理尺度 NPZ、虚拟计量与公差反馈。</p>
{_table(["案例", "SMS schema", "SMS 面", "精确 KL 面", "Nyström KL 面", "细化三角形", "全局偏差跨度 (µm)"], sms_rows)}
<h2><span class="no">2</span>总技术路线与闭环验证</h2>
<div class="cases">
<div class="case-card"><a href="figures/integrated_technical_route.png"><img src="figures/integrated_technical_route.png" alt="总技术路线"></a><div class="body"><h3>面向公差的制造 ↔ 面向制造的公差</h3><p>AP242/QIF 语义、AAGNet、RAG/LLM CAPP、Gaussian-KL SMS、虚拟计量与公差反馈的统一技术路线。</p></div></div>
<div class="case-card"><a href="figures/five_case_benchmark.png"><img src="figures/five_case_benchmark.png" alt="闭环基准指标"></a><div class="body"><h3>13 案例闭环基准</h3><p>语义映射覆盖率、CAPP、SMS、虚拟计量与公差利用率的总体统计；文件名保留历史兼容命名。</p></div></div>
</div>
{_table(["运行级审计项", "值"], validation_rows)}
<p class="src">{root_links}</p>
<h2><span class="no">3</span>逐案例完整证据页</h2>
<div class="cases">{''.join(cards)}</div>
<div class="boundary"><strong>证据边界：</strong>公开 QIF 3.0 MBD 仅六份且不含生产测量结果；SMS 输出是预测而非实测验证；
STC 文件不是独立零件；LLM 使用状态逐案例如实报告，回退案例不可作为 LLM 结果引用。</div>
</main><script>if(location.protocol==='file:'){{document.body.classList.add('file-mode');}}</script></body></html>"""
    destination = run_dir / "index.html"
    destination.write_text(document, encoding="utf-8")
    return destination


def _launcher_script() -> str:
    """One-double-click launcher.

    Prefers the full results server (static files + /api/chat LLM proxy) using
    the project's Python environment; degrades to a plain static server when
    the run directory has been copied away from the project.
    """

    import sys as _sys

    python_exe = Path(_sys.executable)
    server_script = PROJECT_ROOT / "scripts" / "results_server.py"
    return f"""@echo off
rem 结果浏览器一键启动：静态页面 + 三维交互 + LLM 工艺问答（/api/chat）。
cd /d %~dp0
if exist "{python_exe}" if exist "{server_script}" (
  rem 端口 0 由 Windows 每次分配空闲端口，避免旧结果服务占用固定端口。
  "{python_exe}" "{server_script}" --dir "%~dp0." --port 0
  if errorlevel 1 pause
  goto :eof
)
rem 项目环境不可用（run 目录被单独分发）时退化为纯静态服务：3D 可用，问答不可用。
start "" "http://127.0.0.1:8123/index.html"
where python >nul 2>nul
if %errorlevel%==0 (
  python -m http.server 8123
) else (
  py -3 -m http.server 8123
)
"""


def write_run_browser(run_dir: Path) -> dict[str, Any]:
    """Write per-case pages, run index, viewer asset and HTTP launcher."""

    assets = run_dir / "assets"
    assets.mkdir(exist_ok=True)
    viewer_src = WEB_ASSETS / "model-viewer.min.js"
    viewer_available = viewer_src.is_file()
    if viewer_available:
        shutil.copy2(viewer_src, assets / "model-viewer.min.js")
    (run_dir / "view_results.bat").write_text(_launcher_script(), encoding="gbk")
    pages = []
    cases_root = run_dir / "cases"
    if cases_root.is_dir():
        for case_dir in sorted(cases_root.iterdir()):
            if (case_dir / "run_manifest.json").is_file():
                pages.append(str(write_case_page(case_dir)))
    index = _write_index(run_dir)
    return {
        "case_pages": pages,
        "index_page": str(index) if index else None,
        "launcher": str(run_dir / "view_results.bat"),
        "viewer_asset_available": viewer_available,
    }


