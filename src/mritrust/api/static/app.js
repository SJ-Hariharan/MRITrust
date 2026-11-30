"use strict";
/* MRITrust frontend. Everything shown comes from the API; nothing is hardcoded. */

/* ---------- helpers ---------- */
const $ = (s, r = document) => r.querySelector(s);
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ESC[c]);
const isNum = v => typeof v === "number" && isFinite(v);
const pct = (v, d = 1) => (isNum(v) ? (v * 100).toFixed(d) + "%" : "n/a");
const f3 = (v, d = 3) => (isNum(v) ? v.toFixed(d) : "n/a");
const pm = (m, s) => (isNum(m) ? f3(m) + (isNum(s) ? " ± " + f3(s) : "") : "n/a");
const human = k => String(k).replace(/_/g, " ");
const imgSrc = s => (typeof s === "string" && s.startsWith("data:image/") ? esc(s) : "");
const notice = (kind, html) => `<div class="notice ${kind}" role="${kind === "err" ? "alert" : "note"}">${html}</div>`;
const spinner = msg => `<div class="loading" role="status"><span class="spinner"></span>${esc(msg)}</div>`;
/* Provenance label: every results view says whether it shows stored reports or a live model output. */
const prov = (kind, html) => `<p class="prov ${kind}"><span class="prov-k">${kind === "live" ? "Live inference" : "Precomputed"}</span> ${html}</p>`;
let healthP = null;
const getHealth = () => (healthP = healthP || fetchJSON("/api/health"));
const COLORS = ["#0f5e66", "#5b6b8c", "#7a4e7e", "#6f8f3a", "#8a8f98", "#a0522d"];

class ApiError extends Error {
  constructor(msg, status) { super(msg); this.status = status; }
}

async function fetchJSON(url, opts) {
  let r;
  try { r = await fetch(url, opts); }
  catch (e) { throw new ApiError("Cannot reach the server (" + e.message + ").", 0); }
  let body = null;
  try { body = await r.json(); } catch (e) { /* non-JSON body */ }
  if (!r.ok) {
    const d = body && body.detail;
    throw new ApiError(typeof d === "string" ? d : d ? JSON.stringify(d) : `Request failed (HTTP ${r.status}).`, r.status);
  }
  if (body === null) throw new ApiError("The server returned an unreadable response.", r.status);
  return body;
}

/* Generic table. cols: [{h, f(row)->html, n?}] ; rows: array */
function table(cols, rows, cls = "") {
  const head = cols.map(c => `<th scope="col"${c.n ? ' class="n"' : ""}>${esc(c.h)}</th>`).join("");
  const body = rows.map(r => "<tr>" + cols.map(c => `<td${c.n ? ' class="n"' : ""}>${c.f(r)}</td>`).join("") + "</tr>").join("");
  return `<div class="tablewrap"><table class="${cls}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function cell(v) {
  if (v === null || v === undefined) return "n/a";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3);
  if (typeof v === "object") return esc(JSON.stringify(v));
  return esc(v);
}

/* Table from an array of flat objects; columns are the union of keys. */
function objTable(rows, firstKey) {
  const keys = [];
  rows.forEach(r => Object.keys(r).forEach(k => { if (!keys.includes(k)) keys.push(k); }));
  return table(keys.map(k => ({ h: human(k), n: rows.some(r => isNum(r[k])), f: r => cell(r[k]) })), rows.map(r => r), "");
}

/* Best-effort view of an audit value whose exact shape the contract leaves open. */
function anyView(v, keyLabel = "key") {
  if (Array.isArray(v)) {
    return v.length && v.every(x => x && typeof x === "object") ? objTable(v) : `<p>${cell(v)}</p>`;
  }
  if (v && typeof v === "object") {
    const ents = Object.entries(v);
    if (ents.length && ents.every(([, x]) => x && typeof x === "object" && !Array.isArray(x))) {
      return objTable(ents.map(([k, x]) => ({ [keyLabel]: k, ...x })));
    }
    return `<dl class="kv">${ents.map(([k, x]) => `<dt>${esc(human(k))}</dt><dd>${cell(x)}</dd>`).join("")}</dl>`;
  }
  return `<p>${cell(v)}</p>`;
}

/* ---------- tabs ---------- */
const TABS = {
  analyze: initAnalyze, evaluation: loadEvaluation, audit: loadAudit, model: loadModel,
};
const loaded = {};

function showTab(name, focus) {
  if (!TABS[name]) name = "analyze";
  document.querySelectorAll("[role=tab]").forEach(t => {
    const on = t.dataset.tab === name;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    if (on && focus) t.focus();
  });
  document.querySelectorAll("[role=tabpanel]").forEach(p => { p.hidden = p.id !== "tab-" + name; });
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (!loaded[name]) { loaded[name] = true; TABS[name](); }
}

function initTabs() {
  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => showTab(t.dataset.tab));
    t.addEventListener("keydown", e => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (d) { e.preventDefault(); showTab(tabs[(i + d + tabs.length) % tabs.length].dataset.tab, true); }
      else if (e.key === "Home") { e.preventDefault(); showTab(tabs[0].dataset.tab, true); }
      else if (e.key === "End") { e.preventDefault(); showTab(tabs[tabs.length - 1].dataset.tab, true); }
    });
  });
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
  showTab(location.hash.slice(1));
}

/* ---------- Analyze ---------- */
const MAX_BYTES = 10 * 1024 * 1024;
let predictToken = 0;

async function initAnalyze() {
  const health = $("#health");
  health.innerHTML = spinner("Checking model status…");
  try {
    const h = await getHealth();
    if (!h.model_loaded) {
      const pr = h.precomputed_reports || {};
      const avail = ["results", "audit"].filter(k => pr[k] && pr[k].available);
      health.innerHTML = notice("warn", `<strong>Live inference is off: no trained checkpoint is loaded.</strong> ` +
          `Model weights are not distributed with this repository, and the app never substitutes a fake model.<br>` +
          `<span class="small">${esc(h.error || "The server did not give a reason.")}</span>`) +
        (avail.length ? notice("info", `<strong>You can still explore the precomputed results</strong> &mdash; stored report files from the ` +
          `committed experiment runs, no weights or images needed: ` +
          `${pr.results && pr.results.available ? `<a href="#evaluation">Evaluation</a>` : ""}` +
          `${avail.length === 2 ? " and " : ""}${pr.audit && pr.audit.available ? `<a href="#audit">Dataset audit</a>` : ""}.`) : "");
      return;
    }
    health.innerHTML = "";
    $("#uploader").hidden = false;
    bindUploader();
    loadGallery();
  } catch (e) {
    health.innerHTML = notice("err", `<strong>Could not check model status.</strong> ${esc(e.message)}`);
  }
}

function bindUploader() {
  const drop = $("#drop"), input = $("#file");
  input.addEventListener("change", () => { if (input.files[0]) handleFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });
}

function handleFile(file) {
  const err = $("#upload-error");
  err.textContent = "";
  if (!file.type || !file.type.startsWith("image/")) { err.textContent = "That file is not an image. Please choose a PNG, JPEG, BMP or TIFF file."; return; }
  if (file.size > MAX_BYTES) { err.textContent = `File is ${(file.size / 1048576).toFixed(1)} MB; the limit is 10 MB.`; return; }
  document.querySelectorAll(".thumb").forEach(b => b.setAttribute("aria-pressed", "false"));
  predict(file, file.name || "upload");
}

async function loadGallery() {
  const wrap = $("#gallery-wrap"), box = $("#gallery");
  try {
    const items = await fetchJSON("/api/gallery");
    if (!Array.isArray(items) || !items.length) return;
    wrap.hidden = false;
    box.innerHTML = items.map((g, i) => `<button type="button" class="thumb" data-i="${i}" aria-pressed="false">` +
      `<img src="${esc(g.url)}" alt="Sample MRI slice, dataset label ${esc(g.label)}" loading="lazy"><span>${esc(g.label)}</span></button>`).join("");
    box.querySelectorAll(".thumb").forEach(b => b.addEventListener("click", async () => {
      const g = items[+b.dataset.i];
      box.querySelectorAll(".thumb").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
      $("#upload-error").textContent = "";
      $("#result").innerHTML = spinner("Loading sample…");
      try {
        const r = await fetch(g.url);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        predict(await r.blob(), (g.uid || "sample") + ".png");
      } catch (e) {
        $("#result").innerHTML = notice("err", `Could not load the sample image: ${esc(e.message)}`);
      }
    }));
  } catch (e) {
    wrap.hidden = false;
    box.innerHTML = notice("warn", `Sample images are unavailable: ${esc(e.message)}`);
  }
}

async function predict(blob, name) {
  const token = ++predictToken, out = $("#result");
  out.innerHTML = spinner("Running the model…");
  const fd = new FormData();
  fd.append("file", blob, name);
  try {
    const d = await fetchJSON("/api/predict", { method: "POST", body: fd });
    if (token !== predictToken) return;
    renderResult(d);
  } catch (e) {
    if (token !== predictToken) return;
    out.innerHTML = notice("err", `<strong>Prediction failed.</strong> ${esc(e.message)}`);
  }
}

function panel(title, content, caption) {
  return `<figure class="panel"><div class="frame">${content}</div><figcaption>${esc(title)}${caption ? " &middot; " + caption : ""}</figcaption></figure>`;
}
const imgEl = (src, alt, extra = "") => (imgSrc(src) ? `<img src="${imgSrc(src)}" alt="${esc(alt)}" ${extra}>` : "Not provided");

function renderResult(d) {
  const probs = d.probabilities || {};
  const classes = Array.isArray(d.classes) && d.classes.length ? d.classes : Object.keys(probs);
  const warns = Array.isArray(d.warnings) ? d.warnings : [];
  const bars = classes.map(c => {
    const p = probs[c];
    return `<div>${esc(c)}</div><div class="bar" role="img" aria-label="${esc(c)} ${pct(p)}"><i class="${c === d.predicted_class ? "top" : ""}" style="width:${isNum(p) ? Math.max(0, Math.min(1, p)) * 100 : 0}%"></i></div><div class="pv">${pct(p)}</div>`;
  }).join("");
  const run = d.model && d.model.run, sha = d.model && d.model.checkpoint_sha256;
  $("#result").innerHTML =
    `<h2>Result</h2>` +
    prov("live", `computed just now from this image by checkpoint ${esc(run || "?")}${sha ? ` (SHA-256 <code title="${esc(sha)}">${esc(String(sha).slice(0, 12))}…</code>)` : ""}. A research model score, not a diagnosis.`) +
    (warns.length ? notice("warn", `<strong>Input warnings</strong><ul>${warns.map(w => `<li>${esc(w)}</li>`).join("")}</ul>`) : "") +
    `<div class="panels">` +
      panel("Model input", imgEl(d.image_png, "Image as the model saw it")) +
      panel("Grad-CAM heatmap (predicted class)", imgEl(d.heatmap_png || d.gradcam_png, "Grad-CAM heatmap for the predicted class")) +
      `<div><figure class="panel"><div class="frame">${imgEl(d.image_png, "Model input with heatmap overlay")}${imgSrc(d.heatmap_png) ? `<img id="heat" src="${imgSrc(d.heatmap_png)}" alt="" style="opacity:.6">` : ""}</div><figcaption>Overlay on model input</figcaption></figure>` +
      (imgSrc(d.heatmap_png) ? `<label class="blend">Heatmap opacity <input type="range" id="blend" min="0" max="100" value="60" aria-label="Heatmap opacity"><output id="blend-v" class="num">60%</output></label>` : "") + `</div>` +
    `</div>` +
    `<div class="verdict"><div><span class="k">Highest-scoring class</span><span class="big">${esc(d.predicted_class)}</span></div>` +
    `<div><span class="k">Model confidence</span><span class="v">${pct(d.confidence)}</span></div>` +
    `<div><span class="k">Normalized entropy</span><span class="v">${f3(d.entropy_normalized, 2)}</span></div></div>` +
    `<h3>Class probabilities (model scores)</h3><div class="bars">${bars}</div>` +
    (d.input ? `<p class="muted small" style="margin-top:12px">Uploaded image: ${esc(d.input.width)}&times;${esc(d.input.height)}, mode ${esc(d.input.mode)}, ${esc(d.input.format)}.</p>` : "");
  const slider = $("#blend");
  if (slider) slider.addEventListener("input", () => {
    $("#heat").style.opacity = slider.value / 100;
    $("#blend-v").textContent = slider.value + "%";
  });
  $("#disclaimer").textContent = d.disclaimer || "";
  $("#result").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- Evaluation ---------- */
const RESULTS_HELP = "Evaluation results have not been generated yet. Run: mritrust report";

async function loadEvaluation() {
  const root = $("#tab-evaluation");
  root.innerHTML = spinner("Loading evaluation results…");
  let s;
  try { s = await fetchJSON("/api/results"); }
  catch (e) {
    root.innerHTML = notice(e.status === 404 || e.status === 503 ? "warn" : "err",
      e.status === 404 || e.status === 503 ? `${esc(RESULTS_HELP)}` : `Could not load results: ${esc(e.message)}`);
    return;
  }
  const missing = ["aggregate", "confusion", "kaggle_leak_breakdown", "shortcuts", "gradcam_mask"].filter(k => !s[k] || (Array.isArray(s[k]) ? !s[k].length : !Object.keys(s[k]).length));
  let h = `<h2 style="margin-top:28px">Evaluation</h2>` +
    prov("pre", `from the committed file <code>reports/results/summary.json</code>, generated ${esc(s.generated_at || "at an unknown time")} by <code>mritrust report</code> from the saved run outputs. Nothing on this tab is computed by the model now, and it does not need a checkpoint.`) +
    notice("info", `Every test here is <strong>internal</strong>: held-out patients or images from the same public datasets. ` +
      `F-X is a source-shift stress test with unverified labels, not an independent external test, and nothing here is a clinical evaluation.`);
  if (missing.length) h += notice("info", `Sections not present in this results file: ${missing.map(esc).join(", ")}.`);
  root.innerHTML = h + `<div id="ev-ver"></div><div id="ev-agg"></div><div id="ev-pl"></div><div id="ev-cm"></div><div id="ev-rest"></div><div id="ev-bdx"></div>`;
  if (s.verification) renderVerification(s.verification);
  if (Array.isArray(s.patient_level) && s.patient_level.length) renderPatientLevel(s.patient_level);
  if (s.bdx_descriptive && s.bdx_descriptive.audit) renderBdxAudit(s.bdx_descriptive.audit);
  if (s.aggregate && s.aggregate.length) renderAggregate(s);
  if (s.confusion && Object.keys(s.confusion).length) renderRunDetail(s);
  let rest = "";
  const sec = (title, note, rows) => (rows && rows.length ? `<h2>${esc(title)}</h2>${note ? `<p class="muted small">${esc(note)}</p>` : ""}${objTable(rows)}` : "");
  rest += sec("Kaggle leakage breakdown", "Accuracy of Kaggle-protocol runs on test subsets, split by whether the test image duplicates a training image.", s.kaggle_leak_breakdown);
  rest += sec("Shortcut baselines", "Classifiers that see only non-anatomical features. High accuracy here indicates a dataset shortcut.", s.shortcuts);
  rest += sec("Grad-CAM versus tumour mask", "How well the heatmap overlaps the annotated tumour region.", s.gradcam_mask);
  $("#ev-rest").innerHTML = rest;
}

function renderAggregate(s) {
  const agg = s.aggregate, prot = s.protocols || {};
  const protos = [...new Set(agg.map(a => a.protocol))];
  const models = [...new Set(agg.map(a => a.model))];
  const rows = table([
    { h: "Protocol", f: r => `<strong>${esc(r.protocol)}</strong><br><span class="muted small">${esc(prot[r.protocol] || "")}</span>` },
    { h: "Model", f: r => esc(r.model) },
    { h: "Seeds", n: 1, f: r => cell(r.n_seeds) },
    { h: "Accuracy", n: 1, f: r => pm(r.accuracy_mean, r.accuracy_sd) },
    { h: "Macro-F1", n: 1, f: r => pm(r.macro_f1_mean, r.macro_f1_sd) },
    { h: "AUC", n: 1, f: r => f3(r.auc_mean) },
    { h: "ECE", n: 1, f: r => f3(r.ece_mean) },
    { h: "Test n", n: 1, f: r => cell(r.test_n) },
  ], agg);
  $("#ev-agg").innerHTML = `<h2>Protocol comparison</h2><p class="muted small">Mean &plusmn; standard deviation across seeds. Different protocols split the same images differently; higher scores under leaky protocols are not better models.</p>${rows}` +
    `<h2>Macro-F1 by protocol and model</h2><div class="legend">${models.map((m, i) => `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(m)}</span>`).join("")}<span>Whiskers: &plusmn; 1 sd</span></div>` +
    f1Chart(agg, protos, models);
}

function f1Chart(agg, protos, models) {
  const W = 720, L = 70, R = 56, T = 8, bh = 14, gap = 3, grp = 14;
  const gh = models.length * (bh + gap);
  const H = T + protos.length * (gh + grp) + 28, pw = W - L - R;
  const x = v => L + Math.max(0, Math.min(1, v)) * pw;
  let g = "";
  [0, .25, .5, .75, 1].forEach(t => {
    g += `<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 24}" stroke="#e4e4de"/><text x="${x(t)}" y="${H - 10}" text-anchor="middle">${t}</text>`;
  });
  protos.forEach((p, pi) => {
    const y0 = T + pi * (gh + grp);
    g += `<text x="${L - 8}" y="${y0 + gh / 2 + 4}" text-anchor="end" font-weight="600">${esc(p)}</text>`;
    models.forEach((m, mi) => {
      const a = agg.find(r => r.protocol === p && r.model === m);
      if (!a || !isNum(a.macro_f1_mean)) return;
      const y = y0 + mi * (bh + gap), mid = y + bh / 2, sd = isNum(a.macro_f1_sd) ? a.macro_f1_sd : 0;
      g += `<g><title>${esc(p)} / ${esc(m)}: macro-F1 ${f3(a.macro_f1_mean)} ± ${f3(a.macro_f1_sd)} (${esc(a.n_seeds)} seeds)</title>` +
        `<rect x="${L}" y="${y}" width="${x(a.macro_f1_mean) - L}" height="${bh}" fill="${COLORS[mi % COLORS.length]}"/>` +
        (sd ? `<path d="M${x(a.macro_f1_mean - sd)} ${mid}H${x(a.macro_f1_mean + sd)}M${x(a.macro_f1_mean - sd)} ${mid - 4}v8M${x(a.macro_f1_mean + sd)} ${mid - 4}v8" stroke="#1f2328" stroke-width="1.2" fill="none"/>` : "") +
        `<text x="${x(a.macro_f1_mean + sd) + 5}" y="${mid + 4}">${f3(a.macro_f1_mean)}</text></g>`;
    });
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Grouped bar chart of macro-F1 mean with standard deviation error bars for each protocol and model">${g}</svg>`;
}

function renderRunDetail(s) {
  const keys = Object.keys(s.confusion);
  $("#ev-cm").innerHTML = `<h2>Per-run diagnostics</h2><div class="selector"><label for="run-sel">Run</label>` +
    `<select id="run-sel">${keys.map(k => `<option value="${esc(k)}">${esc(k)}</option>`).join("")}</select></div><div id="run-out"></div>`;
  const draw = () => {
    const k = $("#run-sel").value, cm = s.confusion[k];
    const rel = s.reliability && s.reliability[k], roc = s.roc && s.roc[k];
    $("#run-out").innerHTML = `<h3>Confusion matrix</h3>${confusionTable(cm)}<p class="muted small">Rows are true classes, columns are predicted. Shading is the row-normalized share.</p>` +
      `<div class="charts" style="margin-top:24px"><div class="chartbox"><h3>Reliability diagram</h3>${rel && rel.length ? reliabilitySVG(rel) : `<p class="muted">No reliability data for this run.</p>`}</div>` +
      `<div class="chartbox"><h3>ROC curves (one-vs-rest)</h3>${roc && Object.keys(roc).length ? rocSVG(roc) : `<p class="muted">No ROC data for this run.</p>`}</div></div>`;
  };
  $("#run-sel").addEventListener("change", draw);
  draw();
}

function renderVerification(v) {
  const rows = Object.entries(v).filter(([, x]) => x && typeof x === "object").map(([k, x]) => ({
    check: human(k), result: x.ok ? "passed" : "FAILED",
    detail: x.files != null ? `${x.files} split files` : x.runs != null ? `${x.runs} runs` : Array.isArray(x.checked) ? `${x.checked.length} partition checks` : "",
  }));
  $("#ev-ver").innerHTML = `<h2>Integrity checks recorded with these results</h2><p class="muted small">Output of <code>mritrust verify</code> when the report was built. ` +
    `You can rerun the split checks without any data: <code>mritrust verify</code>.</p>` +
    table([{ h: "Check", f: r => esc(r.check) }, { h: "Result", f: r => `<strong>${esc(r.result)}</strong>` }, { h: "Detail", f: r => esc(r.detail) }], rows);
}

function renderPatientLevel(rows) {
  const ci = (r, k) => (r.ci95 && Array.isArray(r.ci95[k]) ? `${f3(r.ci95[k][0])} – ${f3(r.ci95[k][1])}` : "");
  $("#ev-pl").innerHTML = `<h2>Patient-level results (F-P test patients)</h2><p class="muted small">One prediction per patient (mean slice probability). ` +
    `Slices of one patient are correlated, so this is the fairer summary for Figshare. 95% CIs bootstrap over patients; with 46–48 test patients per seed they are wide.</p>` +
    table([
      { h: "Run", f: r => esc(r.run) }, { h: "Patients", n: 1, f: r => cell(r.patients) },
      { h: "Accuracy", n: 1, f: r => f3(r.accuracy) }, { h: "95% CI", n: 1, f: r => ci(r, "accuracy") },
      { h: "Macro-F1", n: 1, f: r => f3(r.macro_f1) }, { h: "95% CI", n: 1, f: r => ci(r, "macro_f1") },
    ], rows);
}

function renderBdxAudit(a) {
  const n = a.n_images, ex = a.excluded_not_independent;
  $("#ev-bdx").innerHTML = `<h2>BDNeuro-MRI v9: candidate external dataset, withdrawn</h2>` +
    notice("warn", `Audited under a protocol committed before evaluation: <strong>${esc(ex)} of ${esc(n)}</strong> images ` +
      `${isNum(ex) && isNum(n) && n ? `(${pct(ex / n)}) ` : ""}duplicate Kaggle v2 or Figshare images (${esc(a.images_exact_copy_of_figshare_or_kaggle)} pixel-identical). ` +
      `It is therefore <strong>not</strong> an independent test set, and no external performance is claimed from it. ` +
      `The descriptive analysis of the remainder is documented in <code>docs/EXTERNAL_BDNEURO.md</code>.`);
}

function confusionTable(cm) {
  const cls = cm.classes || [], m = cm.matrix || [];
  if (!m.length) return `<p class="muted">No matrix for this run.</p>`;
  const rows = m.map((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    return `<tr><th scope="row" class="rowh">${esc(cls[i] ?? i)}</th>` + row.map((v, j) => {
      const f = tot ? v / tot : 0;
      return `<td style="background:rgba(15,94,102,${f.toFixed(3)});color:${f > .5 ? "#fff" : "#1f2328"}"><b>${esc(v)}</b><span>${(f * 100).toFixed(1)}%</span></td>`;
    }).join("") + "</tr>";
  }).join("");
  return `<div class="tablewrap" style="max-width:640px"><table class="cm"><thead><tr><th class="rowh">True \\ Predicted</th>${cls.map(c => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function axes(S, P, xl, yl) {
  const e = S - P, q = [0, .25, .5, .75, 1];
  return q.map(t => `<line x1="${P + t * e}" x2="${P + t * e}" y1="${P}" y2="${S}" stroke="#ececE6"/><line y1="${S - t * e}" y2="${S - t * e}" x1="${P}" x2="${S}" stroke="#ececE6"/>` +
    `<text x="${P + t * e}" y="${S + 14}" text-anchor="middle">${t}</text><text x="${P - 5}" y="${S - t * e + 4}" text-anchor="end">${t}</text>`).join("") +
    `<text x="${(P + S) / 2}" y="${S + 30}" text-anchor="middle">${esc(xl)}</text><text transform="translate(11 ${(P + S) / 2}) rotate(-90)" text-anchor="middle">${esc(yl)}</text>`;
}

function reliabilitySVG(bins) {
  const S = 290, P = 36, e = S - 8 - P, S2 = P + e;
  const X = v => P + v * e, Y = v => S2 - v * e;
  let g = axes(S2, P, "Confidence", "Accuracy");
  bins.forEach(b => {
    if (!isNum(b.lo) || !isNum(b.hi)) return;
    const a = isNum(b.accuracy) ? b.accuracy : 0;
    g += `<g><title>Confidence ${f3(b.lo, 2)}–${f3(b.hi, 2)}: n=${esc(b.n)}, accuracy ${f3(b.accuracy)}, mean confidence ${f3(b.confidence)}</title>` +
      `<rect x="${X(b.lo)}" y="${P}" width="${X(b.hi) - X(b.lo)}" height="${e}" fill="transparent"/>` +
      `<rect x="${X(b.lo) + .5}" y="${Y(a)}" width="${Math.max(0, X(b.hi) - X(b.lo) - 1)}" height="${a * e}" fill="#0f5e66" fill-opacity=".8"/></g>`;
  });
  g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#1f2328" stroke-dasharray="4 3"/>`;
  return `<svg class="chart" viewBox="0 0 ${S} ${S + 4}" role="img" aria-label="Reliability diagram: accuracy per confidence bin against the diagonal of perfect calibration">${g}</svg>` +
    `<p class="muted small">Dashed diagonal is perfect calibration. Hover a bar for bin counts.</p>`;
}

function rocSVG(roc) {
  const S = 290, P = 36, e = S - 8 - P, S2 = P + e, names = Object.keys(roc);
  let g = axes(S2, P, "False positive rate", "True positive rate") +
    `<line x1="${P}" y1="${S2}" x2="${P + e}" y2="${P}" stroke="#9a9a92" stroke-dasharray="4 3"/>`;
  names.forEach((c, i) => {
    const r = roc[c];
    if (!r || !Array.isArray(r.fpr) || !Array.isArray(r.tpr)) return;
    const pts = r.fpr.map((f, j) => `${(P + f * e).toFixed(1)},${(S2 - r.tpr[j] * e).toFixed(1)}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${COLORS[i % COLORS.length]}" stroke-width="1.8"><title>${esc(c)}</title></polyline>`;
  });
  return `<svg class="chart" viewBox="0 0 ${S} ${S + 4}" role="img" aria-label="ROC curves, one per class">${g}</svg>` +
    `<div class="legend">${names.map((c, i) => `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(c)}</span>`).join("")}</div>`;
}

/* ---------- Dataset audit ---------- */
async function loadAudit() {
  const root = $("#tab-audit");
  root.innerHTML = spinner("Loading dataset audit…");
  let a;
  try { a = await fetchJSON("/api/audit"); }
  catch (e) {
    root.innerHTML = notice(e.status === 404 || e.status === 503 ? "warn" : "err",
      e.status === 404 || e.status === 503 ? "The dataset audit report has not been generated yet." : `Could not load the audit: ${esc(e.message)}`);
    return;
  }
  const missing = ["duplicates", "linkage", "kaggle_official_split_patient_overlap", "kaggle_metadata_by_class"].filter(k => a[k] == null);
  const h = (title, note) => `<h2>${esc(title)}</h2>${note ? `<p class="muted small">${esc(note)}</p>` : ""}`;
  let html = `<h2 style="margin-top:28px">Dataset audit</h2>` +
    prov("pre", `from the committed file <code>reports/audit/audit_summary.json</code> (written by <code>mritrust audit</code>). It holds counts only: no images, and no model is involved.`) +
    `<p>Audit of the Kaggle Brain Tumor MRI dataset (version 2) pooled with the original Figshare collection. Duplicate counts depend on the detection method, which is why several criteria are shown; read them as a range, not a single true count.</p>` +
    (missing.length ? notice("info", `Not present in the audit file: ${missing.map(esc).join(", ")}.`) : "");
  if (a.duplicates) {
    const crit = a.criteria || {};
    const rows = Object.entries(a.duplicates).map(([k, v]) => {
      const l = v.kaggle_official_split_leakage || {};
      const pc = Object.entries(l.per_class || {}).map(([c, x]) => `<span style="white-space:nowrap">${esc(c)} ${esc(x)}</span>`).join("<br>");
      return [`<b>${esc(k)}</b><div class="muted small">${esc(crit[k] || "")}</div>`,
        `<span class="num">${esc(l.test_images_sharing_group_with_train)}/${esc(l.test_images)}</span> <span class="muted">(${pct(l.fraction)})</span>`,
        `<span class="small num">${pc}</span>`, `<span class="num">${esc(v.kaggle_groups_size_gt1)}</span>`,
        `<span class="num">${esc(v.kaggle_groups_with_conflicting_labels)}</span>`];
    });
    html += h("Official Kaggle test images that match a training image", "Under each criterion: how many of the official test images belong to a duplicate group that also contains a training image.") +
      `<div class="tablewrap"><table><thead><tr><th>Criterion</th><th>Test images with a train match</th><th>Per class</th><th>Kaggle duplicate groups (&gt;1 image)</th><th>Groups with conflicting labels</th></tr></thead><tbody>` +
      rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("") + `</tbody></table></div>`;
  }
  const kv = (pairs) => `<div class="tablewrap"><table><tbody>${pairs.filter(p => p[1] != null).map(([k, v]) => `<tr><th>${esc(k)}</th><td class="num">${esc(v)}</td></tr>`).join("")}</tbody></table></div>`;
  if (a.kaggle_official_split_patient_overlap) {
    const o = a.kaggle_official_split_patient_overlap;
    html += h("Patient overlap in the official Kaggle split", "Patient identity is recovered only for Kaggle images that could be linked to a Figshare slice.") +
      kv([["Figshare-derived test images", o.figshare_derived_test_images], ["…of which share a patient with training", o.of_which_share_patient_with_train],
          ["Patients in training", o.patients_in_train], ["Patients in test", o.patients_in_test], ["Patients in both", o.patients_in_both]]);
  }
  if (a.linkage) {
    const l = a.linkage;
    html += h("Kaggle → Figshare provenance linkage", l.criterion) +
      kv([["Kaggle images linked to a Figshare slice", l.kaggle_images_linked], ["Kaggle images not linked", l.kaggle_images_unlinked],
          ["Distinct Figshare slices matched", l.distinct_figshare_slices_matched], ["Distinct patients matched", l.distinct_patients_matched],
          ["Kaggle label differs from Figshare label", l.label_mismatch_kaggle_vs_figshare],
          ["Ambiguous links (>1 candidate slice)", l["ambiguous_links(>1 figshare candidate)"]]]);
  }
  if (a.kaggle_metadata_by_class) {
    const m = a.kaggle_metadata_by_class, props = Object.keys(m), classes = Object.keys(m[props[0]] || {});
    const names = { is512: "512×512 px", square: "square", rgb_file: "stored as RGB/palette" };
    html += h("Kaggle file properties by class", "Fraction of files per class. Large differences between classes are shortcuts a model can learn without looking at anatomy.") +
      `<div class="tablewrap"><table><thead><tr><th>Class</th>${props.map(p => `<th>${esc(names[p] || p)}</th>`).join("")}</tr></thead><tbody>` +
      classes.map(c => `<tr><th>${esc(c)}</th>${props.map(p => `<td class="num">${pct(m[p][c])}</td>`).join("")}</tr>`).join("") + `</tbody></table></div>`;
  }
  root.innerHTML = html;
}

/* ---------- Model card ---------- */
async function loadModel() {
  const root = $("#tab-model");
  root.innerHTML = spinner("Loading model card…");
  let m;
  try { m = await fetchJSON("/api/model"); }
  catch (e) {
    if (e.status !== 503) { root.innerHTML = notice("err", `No model card available: ${esc(e.message)}`); return; }
    root.innerHTML = `<h2 style="margin-top:28px">Model card</h2>` +
      notice("warn", `<strong>No checkpoint is loaded</strong>, so there is no live model card. The full written model card is <code>docs/MODEL_CARD.md</code>.`) +
      `<div id="mc-pre"></div>`;
    precomputedCard();
    return;
  }
  const dl = rows => `<dl class="kv">${rows.filter(r => r[1] !== undefined && r[1] !== null && r[1] !== "").map(r => `<dt>${esc(r[0])}</dt><dd>${r[2] ? r[1] : esc(r[1])}</dd>`).join("")}</dl>`;
  const sha = m.checkpoint_sha256 ? `<code class="sha" title="${esc(m.checkpoint_sha256)}" tabindex="0">${esc(m.checkpoint_sha256.slice(0, 16))}…${esc(m.checkpoint_sha256.slice(-8))}</code>` : null;
  const cls = Array.isArray(m.classes) ? m.classes.join(", ") : null;
  let h = `<h2 style="margin-top:28px">Model card</h2>` + dl([
    ["Run", m.run], ["Architecture", m.model_name], ["Protocol", m.protocol ? `${m.protocol}${m.protocol_description ? " — " + m.protocol_description : ""}` : null],
    ["Classes", cls], ["Input size", isNum(m.input_size) ? `${m.input_size} px` : null], ["Seed", m.seed], ["Best epoch", m.best_epoch],
    ["Training images", isNum(m.train_n) ? m.train_n.toLocaleString() : null], ["Validation images", isNum(m.val_n) ? m.val_n.toLocaleString() : null],
    ["Test images", isNum(m.test_n) ? m.test_n.toLocaleString() : null], ["Validation macro-F1", isNum(m.val_macro_f1) ? f3(m.val_macro_f1) : null],
    ["Checkpoint SHA-256", sha, true], ["Dataset", m.dataset],
  ]);
  const tm = m.test_metrics;
  if (tm) {
    const ci = tm.ci95 || {};
    const rows = Object.keys(tm).filter(k => k !== "ci95" && isNum(tm[k])).map(k => ({ k, v: tm[k], ci: ci[k] }));
    h += `<h2>Test metrics</h2>` + table([
      { h: "Metric", f: r => esc(human(r.k)) }, { h: "Value", n: 1, f: r => (r.k === "n" ? esc(r.v) : f3(r.v)) },
      { h: "95% CI", n: 1, f: r => (Array.isArray(r.ci) ? `${f3(r.ci[0])} – ${f3(r.ci[1])}` : "") },
    ], rows) + (isNum(ci.n_clusters) ? `<p class="muted small">Confidence intervals are bootstrapped over ${esc(ci.n_clusters)} patient clusters, not individual images.</p>` : "");
  }
  if (m.external_metrics) h += `<h2>F-X source-shift stress test (not an external test)</h2><p class="muted small">${esc(m.external_metrics_note || "Non-Figshare Kaggle tumour images with unverified labels; not an independent external test.")}</p>` + anyView(m.external_metrics);
  if (Array.isArray(m.limitations) && m.limitations.length) h += `<h2>Limitations</h2><ul>${m.limitations.map(l => `<li>${esc(l)}</li>`).join("")}</ul>`;
  root.innerHTML = h;
}

/* Without a checkpoint: the stored test metrics of the app's default run, clearly labelled as precomputed. */
const DEFAULT_RUN = "F-P__resnet18_ft__s0";
async function precomputedCard() {
  const box = $("#mc-pre");
  let s;
  try { s = await fetchJSON("/api/results"); } catch (e) { return; }
  const r = Array.isArray(s.runs) && s.runs.find(x => x.run === DEFAULT_RUN);
  if (!r) return;
  const row = (name, x) => (x ? { name, n: x.n, acc: x.accuracy, f1: x.macro_f1, auc: x.roc_auc_ovr_macro, ci: (x.ci95 || {}).accuracy } : null);
  const rows = [row("F-P test (internal, held-out patients)", r.test), row("F-X source-shift stress test (unverified labels)", r["external_F-X"])].filter(Boolean);
  box.innerHTML = `<h2>Stored metrics of the app's default run (${esc(DEFAULT_RUN)})</h2>` +
    prov("pre", `from <code>reports/results/summary.json</code>, generated ${esc(s.generated_at || "at an unknown time")}. Slice-level; the CI bootstraps over patients for F-P and images for F-X.`) +
    table([{ h: "Cohort", f: x => esc(x.name) }, { h: "n", n: 1, f: x => cell(x.n) }, { h: "Accuracy", n: 1, f: x => f3(x.acc) },
      { h: "95% CI", n: 1, f: x => (Array.isArray(x.ci) ? `${f3(x.ci[0])} – ${f3(x.ci[1])}` : "") },
      { h: "Macro-F1", n: 1, f: x => f3(x.f1) }, { h: "AUC (OvR macro)", n: 1, f: x => f3(x.auc) }], rows);
}

/* A one-line mode strip under the tabs, so it is always clear whether live inference is on. */
async function initMode() {
  const el = $("#mode");
  try {
    const h = await getHealth();
    const pr = h.precomputed_reports || {};
    const pre = ["results", "audit"].some(k => pr[k] && pr[k].available);
    el.innerHTML = (h.model_loaded
      ? `<span class="dot on"></span>Live inference on &middot; checkpoint <code>${esc(String(h.checkpoint || "").split("/").slice(-2).join("/"))}</code>`
      : `<span class="dot off"></span>Live inference off (no checkpoint)`) +
      ` <span class="sep">|</span> ${pre ? "Precomputed reports available" : "No precomputed reports found"}`;
  } catch (e) {
    el.textContent = "Server status unknown.";
  }
}

initMode();
initTabs();
