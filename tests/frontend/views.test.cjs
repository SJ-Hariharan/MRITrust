// Frontend unit tests: run with `node --test tests/frontend/` (Node >= 18, no npm packages).
// They exercise the pure renderers in src/mritrust/api/static/views.js with API-shaped data.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");

const STATIC = path.join(__dirname, "..", "..", "src", "mritrust", "api", "static");
const V = require(path.join(STATIC, "views.js"));

const base = {
  classes: ["glioma", "meningioma", "pituitary"],
  predicted_class: "meningioma",
  probabilities: { glioma: 0.05, meningioma: 0.9, pituitary: 0.05 },
  raw_probabilities: { glioma: 0.02, meningioma: 0.96, pituitary: 0.02 },
  confidence: 0.9,
  entropy_normalized: 0.3,
  calibration: { applied: true, temperature: 1.5, note: "calibrated" },
  uncertainty: { abstention_threshold: 0.889, threshold_validated: true, below_threshold: false },
  ood: { available: true, score: 1200, threshold: 3390, flagged: false, note: "n" },
  input_quality: { status: "ok", checks: [{ check: "grayscale", status: "ok", message: "fine" }] },
  explanation: { method: "Grad-CAM", target_class: "meningioma", target_layer: "features[-1]", note: "attribution" },
};

test("reported class is shown as a model output, never as a diagnosis", () => {
  const d = { ...base, decision: { status: "class_reported", reported_class: "meningioma", message: "Highest-scoring tumour type." } };
  const html = V.decisionView(d);
  assert.match(html, /meningioma/);
  assert.match(html, /research model output/);
  assert.doesNotMatch(html, /you have|diagnosed|tumour detected|negative/i);
});

test("withheld outcomes report no class and say a withheld result rules nothing out", () => {
  for (const status of ["abstain_low_confidence", "outside_operating_conditions", "reliability_unavailable"]) {
    const html = V.decisionView({ ...base, decision: { status, reported_class: null, message: "No class is reported." } });
    assert.match(html, /No class reported/);
    assert.match(html, /does not mean "no tumour"/);
    assert.doesNotMatch(html, /class="big">meningioma/);
  }
});

test("probability bars use calibrated scores and show the raw score alongside", () => {
  const html = V.probabilityBars(base);
  assert.equal((html.match(/class="bar"/g) || []).length, 3);
  assert.match(html, /90\.0%/);
  assert.match(html, /raw 96\.0%/);
  assert.match(html, /class="top" style="width:90\.00%"/);
  const uncal = V.probabilityBars({ ...base, calibration: { applied: false } });
  assert.doesNotMatch(uncal, /raw /);
});

test("reliability panel separates confidence, calibration, input checks, OOD and explanation", () => {
  const html = V.reliabilityPanel(base);
  for (const k of ["Model confidence", "Calibration", "Input checks", "Out-of-distribution check", "Explanation"]) assert.match(html, new RegExp(k));
  assert.match(html, /Not flagged/);
  const flagged = V.reliabilityPanel({ ...base, ood: { ...base.ood, flagged: true } });
  assert.match(flagged, /<strong>Flagged<\/strong>/);
  const none = V.reliabilityPanel({ ...base, ood: { available: false, note: "Not available for this checkpoint" } });
  assert.match(none, /Not available for this checkpoint/);
});

test("reliability-unavailable state is a distinct outcome with its reason and no threshold claim", () => {
  const d = { ...base, calibration: { applied: false, status: "x" }, reliability: { available: false, code: "stats_mismatch", reason: "checksum differs." },
    uncertainty: { abstention_threshold: null, threshold_validated: false, below_threshold: null },
    ood: { available: false, note: "Not available: the reliability checks are unavailable for this checkpoint." },
    decision: { status: "reliability_unavailable", reported_class: null, message: "unavailable" } };
  const head = V.decisionView(d);
  assert.match(head, /reliability checks unavailable/);
  assert.doesNotMatch(head, /Unknown outcome/);
  const panel = V.reliabilityPanel(d);
  assert.match(panel, /Reliability checks/);
  assert.match(panel, /stats_mismatch/);
  assert.match(panel, /no validated abstention threshold/);
  assert.doesNotMatch(panel, /threshold n\/a/);
});

test("explanation row says Grad-CAM was not computed unless requested, and names the class source", () => {
  const off = V.reliabilityPanel({ ...base, explanation: { method: "Grad-CAM", requested: false, target_class: null } });
  assert.match(off, /not computed \(on request only\)/);
  const sel = V.reliabilityPanel({ ...base, explanation: { ...base.explanation, requested: true, target_class: "pituitary", target_class_source: "requested" } });
  assert.match(sel, /pituitary<\/strong> \(selected\)/);
});

test("all API text is HTML-escaped", () => {
  const evil = "<img src=x onerror=alert(1)>";
  const html = V.decisionView({ ...base, decision: { status: "class_reported", reported_class: evil, message: evil } }) +
    V.reliabilityPanel({ ...base, input_quality: { status: "warn", checks: [{ check: evil, status: "warn", message: evil }] } });
  assert.doesNotMatch(html, /<img src=x/);
  assert.match(html, /&lt;img src=x/);
  assert.equal(V.imgSrc("javascript:alert(1)"), "");
  assert.equal(V.imgSrc("data:image/png;base64,AAA"), "data:image/png;base64,AAA");
});

test("line chart draws one polyline per series with every point", () => {
  const svg = V.lineChart([{ name: "a", x: [0, 1, 2, 3], y: [1, 0.5, 0.3, 0.2] }, { name: "b", x: [0, 1, 2, 3], y: [0.9, 0.6, 0.4, 0.35] }], { xl: "Epoch" });
  const lines = svg.match(/<polyline class="series" points="([^"]+)"/g);
  assert.equal(lines.length, 2);
  assert.equal(lines[0].split(" ").length - 2, 4);
  assert.match(V.lineChart([{ name: "e", x: [], y: [] }]), /No data/);
});

test("training curves come from the run history and mark the selected epoch", () => {
  const run = { best_epoch: 2, history: { epoch: [0, 1, 2], train_loss: [1, 0.5, 0.4], val_loss: [0.9, 0.6, 0.5], val_acc: [0.7, 0.8, 0.9], val_macro_f1: [0.6, 0.8, 0.88] } };
  const html = V.trainingCurves(run);
  assert.equal((html.match(/<svg/g) || []).length, 2);
  assert.match(html, /selected epoch/);
  assert.match(V.trainingCurves({ history: {} }), /No history/);
});

test("confusion table shows counts and row shares", () => {
  const html = V.confusionTable({ classes: ["a", "b"], matrix: [[8, 2], [1, 9]] });
  assert.match(html, /<b>8<\/b><span>80\.0%<\/span>/);
  assert.match(V.confusionTable({ classes: [], matrix: [] }), /No matrix/);
});

test("fetchJSON surfaces API errors and network failures as ApiError", async () => {
  global.fetch = async () => ({ ok: false, status: 415, json: async () => ({ detail: "Unsupported image format GIF." }) });
  await assert.rejects(V.fetchJSON("/api/predict"), e => e instanceof V.ApiError && e.status === 415 && /GIF/.test(e.message));
  global.fetch = async () => { throw new Error("connection refused"); };
  await assert.rejects(V.fetchJSON("/api/health"), e => e.status === 0 && /Cannot reach the server/.test(e.message));
  global.fetch = async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("bad"); } });
  await assert.rejects(V.fetchJSON("/api/health"), /unreadable/);
  global.fetch = async () => ({ ok: true, status: 200, json: async () => ({ status: "ok" }) });
  assert.deepEqual(await V.fetchJSON("/api/health"), { status: "ok" });
});

test("UI source has no hardcoded metrics or mock predictions", () => {
  const src = ["app.js", "pages.js", "views.js"].map(f => fs.readFileSync(path.join(STATIC, f), "utf8")).join("\n");
  assert.doesNotMatch(src, /mock|fake_pred|demo_prediction/i);
  // no literal accuracy/F1-style figures like 0.951 or 97.4% baked into the UI
  assert.doesNotMatch(src.replace(/\/\*[\s\S]*?\*\//g, ""), /\b0\.9\d{2}\b|\b9\d\.\d%/);
  const html = fs.readFileSync(path.join(STATIC, "index.html"), "utf8");
  for (const tab of ["overview", "analyze", "dashboard", "evaluation", "audit", "methodology", "model"]) {
    assert.match(html, new RegExp(`data-tab="${tab}"`));
    assert.match(html, new RegExp(`id="tab-${tab}"`));
  }
  assert.match(html, /name="viewport"/);
});

test("stylesheet has responsive breakpoints for the result and dashboard layouts", () => {
  const css = fs.readFileSync(path.join(STATIC, "style.css"), "utf8");
  assert.match(css, /@media \(max-width: 900px\)[\s\S]*\.result-grid/);
  assert.match(css, /@media \(max-width: 520px\)/);
});
