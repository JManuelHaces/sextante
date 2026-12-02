"""The self-contained annotation page (HTML + CSS + vanilla JS, no network access)."""

from __future__ import annotations

import html
import json
from typing import Any

UI: dict[str, dict[str, str]] = {
    "en": {
        "lang": "en",
        "title": "Feature annotation",
        "instructions": (
            "Each feature is a pattern that the model detects internally. For each one, look "
            "at the samples where it is most active: highlighted image regions and words show "
            "where it fires (brighter means stronger). Describe what they have in common, "
            "then answer the questions. Progress is saved in this browser. When you finish, "
            "download your answers and send the file back."
        ),
        "annotator": "Your name or code",
        "download": "Download answers",
        "load": "Load answers from a file",
        "progress": "completed",
        "examples": "Samples where the feature is most active",
        "detect": "New samples",
        "detect_prompt": (
            "These samples are shown without highlights. Some activate this feature and some "
            "do not. Mark the ones that show the concept you described."
        ),
        "none": "None of them",
        "explanation": "Automatic explanation",
        "locked": "Answer the first question to see it.",
        "prev": "← Previous",
        "next": "Next →",
        "saved": "Saved in this browser",
        "unsaved": "This browser cannot save progress: download your answers before closing.",
        "name_required": "Write your name or code first.",
        "loaded": "Answers loaded",
        "load_error": "That file does not belong to this package.",
        "no_text": "(no text)",
        "sample": "Sample",
        "feature": "Feature",
    },
    "es": {
        "lang": "es",
        "title": "Anotación de features",
        "instructions": (
            "Cada feature es un patrón que el modelo detecta internamente. Para cada una, "
            "revise las muestras donde se activa más: las regiones de la imagen y las palabras "
            "resaltadas indican dónde se activa (más brillante, más fuerte). Describa qué "
            "tienen en común y conteste las preguntas. El avance se guarda en este navegador. "
            "Al terminar, descargue sus respuestas y envíe el archivo."
        ),
        "annotator": "Su nombre o código",
        "download": "Descargar respuestas",
        "load": "Cargar respuestas desde un archivo",
        "progress": "completas",
        "examples": "Muestras donde la feature se activa más",
        "detect": "Muestras nuevas",
        "detect_prompt": (
            "Estas muestras se presentan sin resaltar. Algunas activan esta feature y otras "
            "no. Marque las que muestran el concepto que describió."
        ),
        "none": "Ninguna",
        "explanation": "Explicación automática",
        "locked": "Conteste la primera pregunta para verla.",
        "prev": "← Anterior",
        "next": "Siguiente →",
        "saved": "Guardado en este navegador",
        "unsaved": (
            "Este navegador no puede guardar el avance: descargue sus respuestas antes de cerrar."
        ),
        "name_required": "Escriba primero su nombre o código.",
        "loaded": "Respuestas cargadas",
        "load_error": "Ese archivo no corresponde a este paquete.",
        "no_text": "(sin texto)",
        "sample": "Muestra",
        "feature": "Feature",
    },
}

_CSS = """
:root{--bg:#fafaf9;--panel:#fff;--text:#1c1917;--muted:#78716c;--line:#e7e5e4;
--accent:#0f766e;--accent-soft:#ccfbf1;--warn:#b45309;--done:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--panel:#292524;--text:#f5f5f4;
--muted:#a8a29e;--line:#44403c;--accent:#2dd4bf;--accent-soft:#134e4a;--warn:#fbbf24;
--done:#4ade80}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);
padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header h1{font-size:17px;margin:0;flex:1 1 200px}
header input[type=text]{padding:6px 8px;border:1px solid var(--line);border-radius:6px;
background:var(--bg);color:var(--text);min-width:180px}
button,.button{padding:6px 12px;border:1px solid var(--accent);border-radius:6px;cursor:pointer;
background:var(--accent);color:var(--panel);font:inherit}
button.ghost,.button.ghost{background:transparent;color:var(--accent)}
button:disabled{opacity:.4;cursor:default}
.status{font-size:13px;color:var(--muted)}.status.warn{color:var(--warn)}
.layout{display:flex;gap:16px;padding:16px;max-width:1280px;margin:0 auto}
nav{flex:0 0 120px;position:sticky;top:70px;align-self:flex-start;max-height:80vh;overflow:auto}
nav a{display:block;padding:4px 8px;border-radius:6px;color:var(--text);text-decoration:none;
font-variant-numeric:tabular-nums}
nav a.current{background:var(--accent-soft)}nav a.complete::after{content:" ✓";color:var(--done)}
main{flex:1;min-width:0}
.intro{color:var(--muted);margin:0 0 16px}
h2{margin:0 0 8px}h3{margin:24px 0 8px;font-size:16px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;
overflow-wrap:anywhere}
.card img{width:100%;height:auto;border-radius:4px;display:block;margin-bottom:6px}
.card .meta{font-size:12px;color:var(--muted)}
.card .text{font-size:13px;max-height:220px;overflow:auto;color:var(--text)}
.card.pick{cursor:pointer}.card.pick.on{outline:3px solid var(--accent)}
.card label{display:flex;gap:6px;align-items:center;font-weight:600}
.q{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;
margin:10px 0}
.q p{margin:0 0 8px;font-weight:600}
.q textarea{width:100%;min-height:60px;padding:6px;border:1px solid var(--line);border-radius:6px;
background:var(--bg);color:var(--text);font:inherit}
.opts{display:flex;flex-wrap:wrap;gap:6px 14px}.opts label{display:flex;gap:6px;align-items:center}
.explanation{padding:8px 10px;border-left:3px solid var(--accent);background:var(--accent-soft);
margin-bottom:8px;border-radius:4px}
.locked{color:var(--muted);font-style:italic}
.pager{display:flex;justify-content:space-between;margin:24px 0}
@media (max-width:700px){header{position:static}.layout{flex-direction:column;padding:12px}
nav{flex:none;position:static;display:flex;flex-wrap:wrap;max-height:none}}
"""

_JS = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const T = D.ui, KEY = "sextante:" + D.package_id;
let S = {package_id: D.package_id, annotator: "", answers: {}, detected: {}, current: 0};
let canSave = true;
try { const raw = localStorage.getItem(KEY); if (raw) S = Object.assign(S, JSON.parse(raw)); }
catch (e) { canSave = false; }
const $ = (sel) => document.querySelector(sel);
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "text") n.textContent = v; else if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const k of kids) if (k) n.append(k);
  return n;
}
function save() {
  S.saved_at = new Date().toISOString();
  try { localStorage.setItem(KEY, JSON.stringify(S)); canSave = true; }
  catch (e) { canSave = false; }
  status();
}
function status(msg, warn) {
  const s = $("#status");
  s.textContent = msg || (canSave ? T.saved : T.unsaved);
  s.className = "status" + (warn || !canSave ? " warn" : "");
}
function answers(code) { return S.answers[code] || (S.answers[code] = {}); }
function complete(f) {
  const a = S.answers[f.code] || {};
  const qs = D.questions.filter(q => q.required && (q.id !== "explanation_match" || f.explanation));
  const asked = qs.every(q => a[q.id] !== undefined && a[q.id] !== "");
  return asked && (!f.detect.length || Array.isArray(S.detected[f.code]));
}
function nav() {
  const n = $("nav"); n.replaceChildren();
  D.features.forEach((f, i) => n.append(el("a", {
    href: "#", text: f.code,
    class: (i === S.current ? "current " : "") + (complete(f) ? "complete" : ""),
    onclick: (e) => { e.preventDefault(); go(i); }})));
  const done = D.features.filter(complete).length;
  $("#progress").textContent = done + " / " + D.features.length + " " + T.progress;
}
function metaLine(meta) {
  const parts = Object.entries(meta || {}).map(([k, v]) => k + ": " + v);
  return parts.length ? el("div", {class: "meta", text: parts.join(" · ")}) : null;
}
function question(f, q) {
  const a = answers(f.code), box = el("div", {class: "q"});
  box.append(el("p", {text: q.prompt}));
  if (q.id === "explanation_match") {
    const first = D.questions[0];
    if (!a[first.id]) { box.append(el("div", {class: "locked", text: T.locked})); return box; }
    box.append(el("div", {class: "explanation"}, el("b", {text: T.explanation + ": "}),
      document.createTextNode(f.explanation)));
  }
  const set = (v) => { a[q.id] = v; save(); nav(); };
  if (q.kind === "text") {
    const t = el("textarea", {oninput: (e) => { a[q.id] = e.target.value; save(); },
      onchange: () => { nav(); if (f.explanation && q.id === D.questions[0].id) render(); }});
    t.value = a[q.id] || ""; box.append(t);
  } else {
    const opts = q.kind === "scale"
      ? Array.from({length: q.high - q.low + 1}, (_, i) => [q.low + i, String(q.low + i)])
      : q.options;
    const row = el("div", {class: "opts"});
    for (const [value, label] of opts) {
      const r = el("input", {type: "radio", name: f.code + "-" + q.id,
        onchange: () => set(value)});
      r.checked = a[q.id] === value;
      row.append(el("label", {}, r, document.createTextNode(label)));
    }
    box.append(row);
  }
  return box;
}
function detection(f) {
  const wrap = el("div", {});
  if (!f.detect.length) return wrap;
  wrap.append(el("h3", {text: T.detect}), el("p", {class: "intro", text: T.detect_prompt}));
  const picked = new Set(S.detected[f.code] || []);
  const cards = el("div", {class: "cards"});
  const none = el("input", {type: "checkbox"});
  none.checked = Array.isArray(S.detected[f.code]) && picked.size === 0;
  const commit = () => { S.detected[f.code] = [...picked].sort(); save(); nav(); };
  f.detect.forEach((d, i) => {
    const box = el("input", {type: "checkbox"}); box.checked = picked.has(d.id);
    const card = el("div", {class: "card pick" + (box.checked ? " on" : "")},
      el("label", {}, box, document.createTextNode(T.sample + " " + (i + 1))),
      d.image ? el("img", {src: d.image, alt: ""}) : null,
      metaLine(d.meta), el("div", {class: "text", text: d.text || T.no_text}));
    const toggle = (on) => {
      box.checked = on; card.classList.toggle("on", on);
      on ? picked.add(d.id) : picked.delete(d.id);
      if (on) none.checked = false; commit();
    };
    box.addEventListener("click", (e) => { e.stopPropagation(); toggle(box.checked); });
    card.addEventListener("click", () => toggle(!box.checked));
    cards.append(card);
  });
  none.addEventListener("change", () => {
    if (none.checked) { picked.clear(); cards.querySelectorAll(".card").forEach(c => {
      c.classList.remove("on"); c.querySelector("input").checked = false; }); commit(); }
    else { delete S.detected[f.code]; save(); nav(); }
  });
  wrap.append(cards, el("div", {class: "q"}, el("label", {}, none,
    document.createTextNode(" " + T.none))));
  return wrap;
}
function render() {
  const f = D.features[S.current], m = $("main"); m.replaceChildren();
  if (S.current === 0) m.append(el("p", {class: "intro", text: D.instructions}));
  m.append(el("h2", {text: T.feature + " " + f.code}), el("h3", {text: T.examples}));
  const cards = el("div", {class: "cards"});
  f.examples.forEach((x, i) => cards.append(el("div", {class: "card"},
    x.image ? el("img", {src: x.image, alt: ""}) : null,
    el("div", {class: "meta", text: T.sample + " " + (i + 1)}), metaLine(x.meta),
    el("div", {class: "text", html: x.tokens || T.no_text}))));
  m.append(cards);
  const [first, ...rest] = D.questions;
  m.append(question(f, first), detection(f));
  for (const q of rest) if (q.id !== "explanation_match" || f.explanation) m.append(question(f, q));
  m.append(el("div", {class: "pager"},
    el("button", {class: "ghost", text: T.prev, onclick: () => go(S.current - 1)}),
    el("button", {text: T.next, onclick: () => go(S.current + 1)})));
  m.querySelector(".pager button").disabled = S.current === 0;
  m.querySelector(".pager button:last-child").disabled = S.current === D.features.length - 1;
}
function go(i) {
  if (i < 0 || i >= D.features.length) return;
  S.current = i; save(); nav(); render(); window.scrollTo(0, 0);
}
function download() {
  S.annotator = $("#annotator").value.trim();
  if (!S.annotator) { status(T.name_required, true); $("#annotator").focus(); return; }
  save();
  const out = {package_id: D.package_id, annotator: S.annotator, saved_at: S.saved_at,
    answers: S.answers, detected: S.detected};
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: "application/json"});
  const a = el("a", {href: URL.createObjectURL(blob),
    download: "answers-" + S.annotator.replace(/[^\w.-]+/g, "_") + "-" + D.package_id + ".json"});
  document.body.append(a); a.click(); a.remove();
}
function load(file) {
  const r = new FileReader();
  r.onload = () => {
    try {
      const x = JSON.parse(r.result);
      if (x.package_id !== D.package_id) throw new Error("package");
      Object.assign(S, {annotator: x.annotator || "", answers: x.answers || {},
        detected: x.detected || {}});
      $("#annotator").value = S.annotator; save(); nav(); render(); status(T.loaded);
    } catch (e) { status(T.load_error, true); }
  };
  r.readAsText(file);
}
document.title = D.title; $("h1").textContent = D.title;
$("#annotator").placeholder = T.annotator; $("#annotator").value = S.annotator || "";
$("#annotator").addEventListener("input", (e) => { S.annotator = e.target.value.trim(); save(); });
$("#download").textContent = T.download; $("#download").addEventListener("click", download);
$("#load-label").textContent = T.load;
$("#load").addEventListener("change", (e) => e.target.files[0] && load(e.target.files[0]));
if (S.current >= D.features.length) S.current = 0;
status(); nav(); render();
"""


def render_page(data: dict[str, Any]) -> str:
    """Embed ``data`` as JSON in the page; ``</`` is escaped so it cannot end the script."""
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    lang = data.get("ui", {}).get("lang", "en")
    return f"""<!doctype html>
<html lang="{html.escape(lang)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(data.get("title", "sextante"))}</title>
<style>{_CSS}</style>
</head>
<body>
<header>
<h1></h1>
<span id="progress" class="status"></span>
<input id="annotator" type="text" autocomplete="name">
<button id="download"></button>
<label class="button ghost"><span id="load-label"></span>
<input id="load" type="file" accept=".json" hidden></label>
<span id="status" class="status"></span>
</header>
<div class="layout"><nav></nav><main></main></div>
<script type="application/json" id="data">{payload}</script>
<script>{_JS}</script>
</body>
</html>
"""
