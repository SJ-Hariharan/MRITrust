"use strict";
/* MRITrust frontend. Everything shown comes from the API; nothing is hardcoded.
   Shared helpers and pure renderers live in views.js (loaded first, unit-tested in tests/frontend/). */

const $ = (s, r = document) => r.querySelector(s);
let healthP = null;
const getHealth = () => (healthP = healthP || fetchJSON("/api/health"));
let manifestP = null;
const getManifest = () => (manifestP = manifestP || fetchJSON("/api/manifest").catch(() => null));


/* ---------- tabs ---------- */
const TABS = {
  overview: loadOverview, analyze: initAnalyze, dashboard: loadDashboard, evaluation: loadEvaluation,
  audit: loadAudit, methodology: loadMethodology, model: loadModel,
};
const loaded = {};

function showTab(name, focus) {
  if (!TABS[name]) name = "overview";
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
    const rs = h.reliability_state;
    health.innerHTML = rs && rs.available === false
      ? notice("warn", `<strong>Reliability checks are unavailable for the loaded checkpoint</strong> (${esc(rs.code)}). ` +
          `${esc(rs.reason)} The model still runs and shows raw scores for transparency, but no class will be reported.`)
      : "";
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


let lastUpload = null;
/* Grad-CAM runs only on request: explain=true (highest-scoring class) or target_class=<class>. */
async function predict(blob, name, targetClass, explain) {
  const token = ++predictToken, out = $("#result");
  lastUpload = { blob, name };
  out.innerHTML = spinner(targetClass ? `Computing Grad-CAM for ${targetClass}…` : explain ? "Computing Grad-CAM…" : "Running the model…");
  out.setAttribute("aria-busy", "true");
  const fd = new FormData();
  fd.append("file", blob, name);
  const url = "/api/predict" + (targetClass ? "?target_class=" + encodeURIComponent(targetClass) : explain ? "?explain=true" : "");
  try {
    const d = await fetchJSON(url, { method: "POST", body: fd });
    if (token !== predictToken) return;
    renderResult(d);
  } catch (e) {
    if (token !== predictToken) return;
    out.innerHTML = notice("err", `<strong>Analysis failed.</strong> ${esc(e.message)}` +
      (e.status === 0 ? "" : `<br><span class="small">Nothing was stored. Check the file and try again.</span>`));
  } finally {
    if (token === predictToken) out.removeAttribute("aria-busy");
  }
}

function panel(title, content, caption) {
  return `<figure class="panel"><div class="frame">${content}</div><figcaption>${esc(title)}${caption ? " &middot; " + caption : ""}</figcaption></figure>`;
}
const imgEl = (src, alt, extra = "") => (imgSrc(src) ? `<img src="${imgSrc(src)}" alt="${esc(alt)}" ${extra}>` : "Not provided");

function renderResult(d) {
  const m = d.model || {}, e = d.explanation || {}, classes = Array.isArray(d.classes) ? d.classes : [];
  const sha = m.checkpoint_sha256;
  const hasCam = e.requested !== false && imgSrc(d.heatmap_png);
  const camSel = hasCam && classes.length ? `<label class="camsel">Grad-CAM for class <select id="cam-class">` +
    classes.map(c => `<option value="${esc(c)}"${c === e.target_class ? " selected" : ""}>${esc(c)}${c === d.predicted_class ? " (highest score)" : ""}</option>`).join("") +
    `</select></label>` : "";
  const camPanel = hasCam
    ? `<div><figure class="panel"><div class="frame">${imgEl(d.image_png, "Model input with Grad-CAM overlay")}<img id="heat" src="${imgSrc(d.heatmap_png)}" alt="" style="opacity:.6"></div>` +
      `<figcaption>Grad-CAM for <strong>${esc(e.target_class)}</strong></figcaption></figure>` +
      `<label class="blend">Heatmap opacity <input type="range" id="blend" min="0" max="100" value="60" aria-label="Heatmap opacity"><output id="blend-v" class="num">60%</output></label></div>`
    : `<figure class="panel"><div class="frame cam-off"><button type="button" id="cam-run" class="btn">Compute Grad-CAM</button></div>` +
      `<figcaption>Grad-CAM is computed only on request (a second pass with backpropagation).</figcaption></figure>`;
  $("#result").innerHTML =
    `<h2>Result</h2>` +
    prov("live", `computed just now from this image by ${esc(m.model_name || m.run || "the loaded checkpoint")}${m.model_version ? ` v${esc(m.model_version)}` : ""}` +
      `${sha ? ` (checkpoint SHA-256 <code title="${esc(sha)}">${esc(String(sha).slice(0, 12))}…</code>)` : ""}. A research model output, not a diagnosis.`) +
    decisionView(d) +
    `<div class="result-grid"><div>` +
      `<h3>Class scores${d.calibration && d.calibration.applied ? " (calibrated)" : " (raw softmax)"}</h3>${probabilityBars(d)}` +
      `<h3 style="margin-top:22px">Reliability of this output</h3>${reliabilityPanel(d)}` +
    `</div><div>` +
      `<div class="panels two">` +
        panel("Model input (after preprocessing)", imgEl(d.image_png, "Image as the model saw it")) +
        camPanel +
      `</div>${camSel}` +
      `<p class="muted small">${esc(e.note || "")}</p>` +
    `</div></div>` +
    `<details class="more"><summary>Preprocessing and input details</summary>` +
      `<p class="small">${(d.preprocessing && d.preprocessing.steps || []).map(esc).join(" &rarr; ")}. No augmentation at inference.</p>` +
      (d.input ? `<p class="small">Uploaded image: ${esc(d.input.width)}&times;${esc(d.input.height)}, mode ${esc(d.input.mode)}, ${esc(d.input.format)}. Not stored.</p>` : "") +
      `<p class="small">Architecture ${esc(m.architecture)}, run <code>${esc(m.run)}</code>.</p></details>`;
  const slider = $("#blend");
  if (slider) slider.addEventListener("input", () => {
    $("#heat").style.opacity = slider.value / 100;
    $("#blend-v").textContent = slider.value + "%";
  });
  const sel = $("#cam-class");
  if (sel && lastUpload) sel.addEventListener("change", () => predict(lastUpload.blob, lastUpload.name, sel.value));
  const run = $("#cam-run");
  if (run && lastUpload) run.addEventListener("click", () => predict(lastUpload.blob, lastUpload.name, null, true));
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
/* Without a checkpoint: the stored test metrics of the manifest's run, clearly labelled as precomputed. */
async function precomputedCard() {
  const box = $("#mc-pre");
  let s;
  const man = await getManifest();
  const runName = man && man.run;
  try { s = await fetchJSON("/api/results"); } catch (e) { return; }
  const r = runName && Array.isArray(s.runs) && s.runs.find(x => x.run === runName);
  if (!r) return;
  const row = (name, x) => (x ? { name, n: x.n, acc: x.accuracy, f1: x.macro_f1, auc: x.roc_auc_ovr_macro, ci: (x.ci95 || {}).accuracy } : null);
  const rows = [row("F-P test (internal, held-out patients)", r.test), row("F-X source-shift stress test (unverified labels)", r["external_F-X"])].filter(Boolean);
  box.innerHTML = `<h2>Stored metrics of the selected model (${esc(runName)})</h2>` +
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