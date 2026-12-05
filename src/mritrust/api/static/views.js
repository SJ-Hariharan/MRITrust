"use strict";
/* MRITrust view helpers: pure functions (data -> HTML/SVG string), no DOM access, no network
   except fetchJSON. Loaded before app.js in the browser; also loaded by the Node tests in
   tests/frontend/. Everything rendered comes from API responses; nothing is hardcoded. */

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
function objTable(rows) {
  const keys = [];
  rows.forEach(r => Object.keys(r).forEach(k => { if (!keys.includes(k)) keys.push(k); }));
  return table(keys.map(k => ({ h: human(k), n: rows.some(r => isNum(r[k])), f: r => cell(r[k]) })), rows, "");
}

/* Best-effort view of a value whose exact shape the contract leaves open. */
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

/* ---------------- prediction result pieces ---------------- */
const DECISION = {
  class_reported: { cls: "ok", title: "Class reported" },
  abstain_low_confidence: { cls: "hold", title: "No class reported: confidence too low" },
  outside_operating_conditions: { cls: "hold", title: "No class reported: image outside the model's operating conditions" },
  reliability_unavailable: { cls: "hold", title: "No class reported: reliability checks unavailable" },
};

/* The headline of a result. Never phrased as a diagnosis; a withheld result is never "negative". */
function decisionView(d) {
  const dec = (d && d.decision) || {};
  const meta = DECISION[dec.status] || { cls: "hold", title: "Unknown outcome" };
  const head = dec.status === "class_reported"
    ? `<span class="k">Highest-scoring tumour type (research model output)</span><span class="big">${esc(dec.reported_class)}</span>`
    : `<span class="k">Outcome</span><span class="big hold">${esc(meta.title)}</span>`;
  return `<div class="decision ${meta.cls}" role="status">${head}<p>${esc(dec.message || "")}</p>` +
    (dec.status !== "class_reported" ? `<p class="small">A withheld result does not mean "no tumour": the model has no such class and cannot rule anything out.</p>` : "") +
    `</div>`;
}

function probabilityBars(d) {
  const probs = d.probabilities || {}, raw = d.raw_probabilities || {};
  const classes = Array.isArray(d.classes) && d.classes.length ? d.classes : Object.keys(probs);
  const cal = d.calibration && d.calibration.applied;
  const top = d.predicted_class;
  return `<div class="bars">` + classes.map(c => {
    const p = probs[c];
    const w = isNum(p) ? Math.max(0, Math.min(1, p)) * 100 : 0;
    return `<div>${esc(c)}</div><div class="bar" role="img" aria-label="${esc(c)} ${pct(p)}"><i class="${c === top ? "top" : ""}" style="width:${w.toFixed(2)}%"></i></div>` +
      `<div class="pv">${pct(p)}${cal && isNum(raw[c]) ? `<span class="rawp" title="uncalibrated softmax">raw ${pct(raw[c])}</span>` : ""}</div>`;
  }).join("") + `</div>`;
}

function statusRow(label, state, text) {
  return `<li class="st ${esc(state)}"><span class="st-k">${esc(label)}</span><span class="st-v">${text}</span></li>`;
}

/* Model prediction / confidence / calibration / input validity / OOD / explanation, each distinct. */
function reliabilityPanel(d) {
  const c = d.calibration || {}, u = d.uncertainty || {}, o = d.ood || {}, q = d.input_quality || {}, e = d.explanation || {};
  const rows = [];
  const rel = d.reliability || {};
  if (rel.available === false) rows.push(statusRow("Reliability checks", "warn",
    `<strong>Unavailable</strong> (${esc(rel.code || "unknown")}): ${esc(rel.reason || "")} No class is reported without them.`));
  rows.push(statusRow("Model confidence", u.below_threshold ? "warn" : isNum(u.abstention_threshold) ? "ok" : "na",
    `${pct(d.confidence)} ${c.applied ? "(calibrated)" : "(raw softmax)"}; ` +
    (isNum(u.abstention_threshold) ? `abstention threshold ${pct(u.abstention_threshold, 0)} chosen on validation data.`
      : "no validated abstention threshold applies.") + ` Normalised entropy ${f3(d.entropy_normalized, 2)}.`));
  rows.push(statusRow("Calibration", c.applied ? "ok" : "warn",
    c.applied ? `Temperature scaling, T = ${f3(c.temperature, 2)}. ${esc(c.note || "")}` : esc(c.status || c.note || "Not applied.")));
  rows.push(statusRow("Input checks", q.status === "ok" ? "ok" : "warn",
    (q.checks || []).map(k => `<span class="chk ${esc(k.status)}">${esc(human(k.check))}: ${esc(k.message)}</span>`).join("") || "No checks reported."));
  rows.push(statusRow("Out-of-distribution check", !o.available ? "na" : o.flagged ? "warn" : "ok",
    o.available ? `${o.flagged ? "<strong>Flagged</strong>" : "Not flagged"}: Mahalanobis score ${f3(o.score, 0)} vs threshold ${f3(o.threshold, 0)}. ${esc(o.note || "")}`
      : esc(o.note || "Not available.")));
  rows.push(statusRow("Explanation", "na", e.requested === false ? `${esc(e.method || "Grad-CAM")} not computed (on request only).`
    : `${esc(e.method || "Grad-CAM")} for class <strong>${esc(e.target_class)}</strong>` +
      `${e.target_class_source === "requested" ? " (selected)" : " (highest score)"} at layer <code>${esc(e.target_layer)}</code>. ${esc(e.note || "")}`));
  return `<ul class="status">${rows.join("")}</ul>`;
}

/* ---------------- small SVG charts ---------------- */
function axes(S, P, xl, yl) {
  const e = S - P, q = [0, .25, .5, .75, 1];
  return q.map(t => `<line x1="${P + t * e}" x2="${P + t * e}" y1="${P}" y2="${S}" stroke="#ececE6"/><line y1="${S - t * e}" y2="${S - t * e}" x1="${P}" x2="${S}" stroke="#ececE6"/>` +
    `<text x="${P + t * e}" y="${S + 14}" text-anchor="middle">${t}</text><text x="${P - 5}" y="${S - t * e + 4}" text-anchor="end">${t}</text>`).join("") +
    `<text x="${(P + S) / 2}" y="${S + 30}" text-anchor="middle">${esc(xl)}</text><text transform="translate(11 ${(P + S) / 2}) rotate(-90)" text-anchor="middle">${esc(yl)}</text>`;
}

/* Line chart. series: [{name, x:[], y:[], dash?}] ; opts: {xl, yl, ymin, ymax, w, h, marks:[{x,label}]} */
function lineChart(series, opts = {}) {
  const W = opts.w || 460, H = opts.h || 260, L = 58, R = 12, T = 12, B = 40;
  const xs = series.flatMap(s => s.x).filter(isNum), ys = series.flatMap(s => s.y).filter(isNum);
  if (!xs.length || !ys.length) return `<p class="muted">No data.</p>`;
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = isNum(opts.ymin) ? opts.ymin : Math.min(...ys), y1 = isNum(opts.ymax) ? opts.ymax : Math.max(...ys);
  const X = v => L + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - L - R);
  const Y = v => T + (1 - (y1 === y0 ? 0.5 : (Math.min(Math.max(v, y0), y1) - y0) / (y1 - y0))) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (i / 4) * (y1 - y0);
    g += `<line x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="#ececE6"/><text x="${L - 5}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${+v.toFixed(3)}</text>`;
  }
  const intX = xs.every(Number.isInteger);
  const ticks = intX ? Math.min(6, Math.max(1, x1 - x0)) : 5;
  for (let i = 0; i <= ticks; i++) {
    const v = x0 + (i / ticks) * (x1 - x0);
    g += `<text x="${X(v).toFixed(1)}" y="${H - B + 16}" text-anchor="middle">${+v.toFixed(2)}</text>`;
  }
  (opts.marks || []).forEach(m => {
    const right = X(m.x) > (L + W - R) / 2;
    g += `<line x1="${X(m.x).toFixed(1)}" x2="${X(m.x).toFixed(1)}" y1="${T}" y2="${H - B}" stroke="#9a9a92" stroke-dasharray="3 3"/>` +
      `<text x="${(X(m.x) + (right ? -4 : 4)).toFixed(1)}" y="${T + 10}" text-anchor="${right ? "end" : "start"}">${esc(m.label)}</text>`;
  });
  series.forEach((s, i) => {
    const pts = s.x.map((xv, j) => (isNum(xv) && isNum(s.y[j]) ? `${X(xv).toFixed(1)},${Y(s.y[j]).toFixed(1)}` : null)).filter(Boolean).join(" ");
    g += `<polyline class="series" points="${pts}" fill="none" stroke="${s.color || COLORS[i % COLORS.length]}" stroke-width="1.8"${s.dash ? ' stroke-dasharray="5 3"' : ""}><title>${esc(s.name)}</title></polyline>`;
  });
  g += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${esc(opts.xl || "")}</text>` +
    `<text transform="translate(11 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(opts.yl || "")}</text>`;
  const legend = `<div class="legend">${series.map((s, i) => `<span><i style="background:${s.color || COLORS[i % COLORS.length]}"></i>${esc(s.name)}</span>`).join("")}</div>`;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.label || "Line chart")}">${g}</svg>${legend}`;
}

/* Grouped histogram from shared bin edges. groups: {name: counts[]}; normalised to proportions per group. */
function histChart(edges, groups, opts = {}) {
  const names = Object.keys(groups);
  const series = names.map((n, i) => {
    const c = groups[n], tot = c.reduce((a, b) => a + b, 0) || 1;
    return { name: `${n} (n=${tot})`, x: edges.slice(0, -1).map((e, j) => (e + edges[j + 1]) / 2), y: c.map(v => v / tot), color: COLORS[i % COLORS.length] };
  });
  return lineChart(series, { ...opts, ymin: 0, label: opts.label || "Histogram" });
}

function reliabilitySVG(bins) {
  const S = 290, P = 36, e = S - 8 - P, S2 = P + e;
  const X = v => P + v * e, Y = v => S2 - v * e;
  let g = axes(S2, P, "Confidence", "Accuracy");
  (bins || []).forEach(b => {
    if (!isNum(b.lo) || !isNum(b.hi)) return;
    const a = isNum(b.accuracy) ? b.accuracy : 0;
    g += `<g><title>Confidence ${f3(b.lo, 2)}–${f3(b.hi, 2)}: n=${esc(b.n)}, accuracy ${f3(b.accuracy)}, mean confidence ${f3(b.confidence)}</title>` +
      `<rect x="${X(b.lo)}" y="${P}" width="${X(b.hi) - X(b.lo)}" height="${e}" fill="transparent"/>` +
      `<rect x="${X(b.lo) + .5}" y="${Y(a)}" width="${Math.max(0, X(b.hi) - X(b.lo) - 1)}" height="${a * e}" fill="#0f5e66" fill-opacity=".8"/></g>`;
  });
  g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#1f2328" stroke-dasharray="4 3"/>`;
  return `<svg class="chart" viewBox="0 0 ${S} ${S + 4}" role="img" aria-label="Reliability diagram: accuracy per confidence bin against the diagonal of perfect calibration">${g}</svg>`;
}

function confusionTable(cm) {
  const cls = (cm && cm.classes) || [], m = (cm && cm.matrix) || [];
  if (!m.length) return `<p class="muted">No matrix for this run.</p>`;
  const rows = m.map((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    return `<tr><th scope="row" class="rowh">${esc(cls[i] ?? i)}</th>` + row.map(v => {
      const f = tot ? v / tot : 0;
      return `<td style="background:rgba(15,94,102,${f.toFixed(3)});color:${f > .5 ? "#fff" : "#1f2328"}"><b>${esc(v)}</b><span>${(f * 100).toFixed(1)}%</span></td>`;
    }).join("") + "</tr>";
  }).join("");
  return `<div class="tablewrap" style="max-width:640px"><table class="cm"><thead><tr><th class="rowh">True \\ Predicted</th>${cls.map(c => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* Training curves of one run from reports/training/training_curves.json */
function trainingCurves(run) {
  const h = (run && run.history) || {};
  if (!Array.isArray(h.epoch) || !h.epoch.length) return `<p class="muted">No history for this run.</p>`;
  const best = isNum(run.best_epoch) ? [{ x: run.best_epoch, label: "selected epoch" }] : [];
  return `<div class="charts"><div class="chartbox"><h3>Loss</h3>` +
    lineChart([{ name: "train (weighted, augmented)", x: h.epoch, y: h.train_loss }, { name: "validation", x: h.epoch, y: h.val_loss, dash: true }],
      { xl: "Epoch", yl: "Cross-entropy", ymin: 0, marks: best, label: "Training and validation loss per epoch" }) +
    `</div><div class="chartbox"><h3>Validation metrics</h3>` +
    lineChart([{ name: "val macro-F1", x: h.epoch, y: h.val_macro_f1 }, { name: "val accuracy", x: h.epoch, y: h.val_acc, dash: true }],
      { xl: "Epoch", yl: "Score", marks: best, label: "Validation macro-F1 and accuracy per epoch" }) + `</div></div>`;
}

if (typeof module !== "undefined") {
  module.exports = { esc, pct, f3, pm, human, imgSrc, notice, prov, ApiError, fetchJSON, table, cell, objTable, anyView,
    decisionView, probabilityBars, reliabilityPanel, lineChart, histChart, reliabilitySVG, confusionTable, trainingCurves, DECISION };
}
