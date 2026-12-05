"use strict";
/* Overview, Dashboard and Methodology tabs. Every number comes from a committed report served by
   the API (reports/*.json via /api/reports/<name>, /api/results, /api/manifest, /api/methodology). */

const reportP = {};
const getReport = name => (reportP[name] = reportP[name] || fetchJSON("/api/reports/" + name));
const settled = async p => { try { return { ok: true, v: await p }; } catch (e) { return { ok: false, e }; } };
const missing = (what, e) => notice(e && e.status === 404 ? "warn" : "err", `${esc(what)} unavailable: ${esc(e ? e.message : "unknown error")}`);
const figure = (name, alt, caption) => `<figure class="fig"><img src="/api/figures/${esc(name)}.png" alt="${esc(alt)}" loading="lazy" onerror="this.closest('figure').hidden=true"><figcaption>${caption}</figcaption></figure>`;

/* ---------------- Overview (landing) ---------------- */
async function loadOverview() {
  const root = $("#tab-overview");
  root.innerHTML = `
  <section class="hero">
    <p class="eyebrow">Educational research prototype &middot; not a medical device</p>
    <h2>How far can you trust a brain-MRI tumour-type classifier?</h2>
    <p class="lead">MRITrust classifies single, curated 2-D T1-weighted contrast-enhanced MRI slices into three tumour types
      (glioma, meningioma, pituitary). Its purpose is to show <em>how</em> such a model should be evaluated: leakage-free patient-level
      splits, metrics beyond accuracy, calibrated confidence, abstention, an out-of-distribution check and tested Grad-CAM explanations.</p>
    <div class="cta"><a class="btn primary" href="#analyze">Analyse a slice</a><a class="btn" href="#dashboard">Research dashboard</a><a class="btn" href="#methodology">Methodology</a></div>
  </section>
  <div id="ov-facts">${spinner("Loading measured results…")}</div>
  <div class="cols">
    <section><h2>What it does</h2><ul class="ticks">
      <li>Audits the data for exact and near-duplicates, patient overlap and provenance, and splits by patient.</li>
      <li>Trains and compares four CNNs on the same splits (3 seeds each) and selects the deployed model on validation data only.</li>
      <li>Reports per-class sensitivity, specificity, macro-F1, ROC/PR-AUC, patient-level results and bootstrap confidence intervals.</li>
      <li>Calibrates scores (temperature scaling), withholds low-confidence outputs and flags inputs unlike the training data.</li>
      <li>Shows Grad-CAM for any class, with randomisation, stability and mask-overlap checks.</li>
    </ul></section>
    <section><h2>What it does not do</h2><ul class="crosses">
      <li>It does not detect tumours or say whether anyone has one: there is no "no tumour" class.</li>
      <li>It is not validated on any independent hospital or scanner, and not clinically validated.</li>
      <li>It does not read whole scans, other sequences, or produce tumour outlines.</li>
      <li>A withheld or low score never rules anything out. Consult a qualified clinician for any medical question.</li>
    </ul></section>
  </div>`;
  const [man, sel, rel, res] = await Promise.all([settled(getManifest()), settled(getReport("selection")), settled(getReport("reliability")), settled(fetchJSON("/api/results"))]);
  const facts = [];
  const run = man.ok && man.v ? man.v.run : null;
  if (sel.ok) {
    const t = (sel.v.table || []).find(x => x.model === sel.v.selected_model);
    if (t) facts.push(["Selected model", `${esc(sel.v.selected_model)}`, `validation macro-F1 ${pm(t.val_macro_f1_mean, t.val_macro_f1_sd)} over ${esc(t.n_seeds)} seeds`]);
  }
  if (res.ok && run) {
    const r = (res.v.runs || []).find(x => x.run === run);
    const ci = (r && r.test && r.test.ci95) || {};
    if (r && r.test) facts.push([isNum(ci.n_clusters) ? `Held-out test (${esc(ci.n_clusters)} unseen patients)` : "Held-out test", `${f3(r.test.macro_f1)} macro-F1`,
      `accuracy ${f3(r.test.accuracy)}` + (Array.isArray(ci.accuracy) ? `, 95% patient-bootstrap CI ${f3(ci.accuracy[0])}–${f3(ci.accuracy[1])}` : "")]);
    if (r && r["external_F-X"]) facts.push(["Other-source stress test", `${f3(r["external_F-X"].macro_f1)} macro-F1`, `non-Figshare Kaggle images, unverified labels (accuracy ${f3(r["external_F-X"].accuracy)})`]);
  }
  if (rel.ok) {
    const nt = rel.v.deployed_decisions && rel.v.deployed_decisions.kaggle_no_tumour;
    facts.push(["Abstention on test", pct(rel.v.abstention.test.coverage) + " answered", `accuracy on answered ${pct(rel.v.abstention.test.selective_accuracy)} vs ${pct(rel.v.abstention.test.full_coverage_accuracy)} overall`]);
    if (nt) facts.push(["Tumour-free slices still given a class", pct(nt.would_show_a_class), "after the OOD check and abstention (the model has no 'no tumour' class)"]);
  }
  $("#ov-facts").innerHTML = facts.length ? `<h2>Measured, not claimed</h2>` + prov("pre", "from the committed reports; see the Dashboard for the full numbers and their caveats.") +
    `<div class="facts">${facts.map(f => `<div class="fact"><span class="k">${esc(f[0])}</span><span class="v">${f[1]}</span><span class="s">${f[2]}</span></div>`).join("")}</div>`
    : notice("warn", "No committed reports found; run the pipeline (see README).");
}

/* ---------------- Dashboard ---------------- */
async function loadDashboard() {
  const root = $("#tab-dashboard");
  root.innerHTML = `<h2 style="margin-top:28px">Research dashboard</h2>` +
    prov("pre", "every chart and table here is drawn from committed report files generated by the pipeline commands named in each section.") +
    `<nav class="toc" aria-label="Dashboard sections">${[["db-data", "Dataset"], ["db-sel", "Model comparison"], ["db-train", "Training curves"], ["db-test", "Test performance"],
      ["db-cal", "Calibration"], ["db-abst", "Abstention"], ["db-ood", "Out-of-distribution"], ["db-err", "Errors"], ["db-pat", "Patients & policy"], ["db-xai", "Explainability"], ["db-lim", "Limitations"]]
      .map(([id, t]) => `<a href="#dashboard" data-jump="${id}">${t}</a>`).join("")}</nav>` +
    ["db-data", "db-sel", "db-train", "db-test", "db-cal", "db-abst", "db-ood", "db-err", "db-pat", "db-xai", "db-lim"].map(id => `<section id="${id}">${spinner("Loading…")}</section>`).join("");
  root.querySelectorAll("[data-jump]").forEach(a => a.addEventListener("click", ev => { ev.preventDefault(); document.getElementById(a.dataset.jump).scrollIntoView({ behavior: "smooth" }); }));
  const [ds, sel, tr, res, rel, err, xai, man, pat] = await Promise.all(["dataset", "selection", "training"].map(n => settled(getReport(n)))
    .concat([settled(fetchJSON("/api/results")), settled(getReport("reliability")), settled(getReport("errors")), settled(getReport("explainability")), settled(getManifest()),
      settled(getReport("patients"))]));
  const run = man.ok && man.v ? man.v.run : sel.ok ? sel.v.selected_run : null;
  /* each section renders independently: a malformed or older report breaks only its own section */
  const put = (id, title, what, r, fn) => {
    const el = $("#" + id);
    if (!r.ok) { el.innerHTML = title ? `<h2>${esc(title)}</h2>` + missing(what, r.e) : ""; return; }
    try { const h = fn(r.v); if (typeof h === "string") el.innerHTML = h; }
    catch (e) { el.innerHTML = `<h2>${esc(title || what)}</h2>` + notice("err", `${esc(what)} could not be displayed (${esc(e.message)}); the report file may be from an older version.`); }
  };
  put("db-data", "Dataset", "Dataset report", ds, dashDataset);
  put("db-sel", "Model comparison", "Model selection", sel, dashSelection);
  put("db-train", "Training curves", "Training curves", tr, v => dashTraining(v, run));
  put("db-test", "Test performance", "Results", res, v => dashTest(v, run));
  put("db-cal", "Calibration", "Reliability report", rel, dashCalibration);
  put("db-abst", "", "Abstention", rel, dashAbstention);
  put("db-ood", "", "Out-of-distribution", rel, dashOOD);
  put("db-err", "Errors", "Error analysis", err, dashErrors);
  put("db-pat", "Patients and deployed policy", "Patient-level analysis", pat, dashPatients);
  put("db-xai", "Explainability", "Explainability checks", xai, dashXai);
  $("#db-lim").innerHTML = `<h2>Known limitations</h2>` + (man.ok && man.v ? `<ul>${(man.v.known_limitations || []).map(l => `<li>${esc(l)}</li>`).join("")}</ul>` : "") +
    `<p class="small">Full register: <code>docs/LIMITATION_REGISTER.md</code>.</p>`;
}

/* Aggregates only: the report contains no patient identifiers. */
function dashPatients(r) {
  const e = r.errors, pol = r.policy, ci = r.bootstrap.confidence_intervals_95_percentile, mg = e.affected_patient_concentration;
  const ruleRows = (name, t, accNote) => ["confidence_only", "ood_only", "combined"].map(k => ({ set: name, rule: k.replace("_", " "),
    n: t[k].n, coverage: t[k].coverage, acc: t[k].accepted_accuracy, note: accNote }));
  const rows = ruleRows("F-P test (46 patients)", pol.test, "").concat(ruleRows("F-X source shift", pol.fx_source_shift, "unverified labels"));
  const nt = pol.kaggle_no_tumour;
  const ciTxt = k => (ci[k] ? `${f3(ci[k].lower)}–${f3(ci[k].upper)}` : "n/a");
  return `<h2>Patients and deployed policy</h2><p class="muted small">From <code>mritrust patient-eval</code> (saved predictions and reliability scores of the deployed run; ` +
    `inputs identified by SHA-256 in <code>reports/patients/patient_analysis.json</code>). Aggregates only; no patient identifiers.</p>` +
    `<h3>Meningioma slices called glioma</h3><p>${esc(e.meningioma_to_glioma_slices)} of ${esc(e.all_errors)} test errors, from <strong>${esc(mg.affected_patients)}</strong> of ` +
    `${esc(e.test_meningioma_patients)} meningioma patients (${esc(e.total_test_patients)} test patients). Slices per affected patient: ${esc(mg.slice_counts_desc.join(", "))}. ` +
    (e.meningioma_to_glioma_under_combined_rule ? `The deployed rules withhold ${esc(e.meningioma_to_glioma_under_combined_rule.withheld)}; ` +
      `${esc(e.meningioma_to_glioma_under_combined_rule.still_reported_as_glioma)} are still reported as glioma.` : "") + `</p>` +
    `<h3>Coverage and accuracy on accepted slices, by rule</h3>` +
    table([{ h: "Set", f: x => esc(x.set) }, { h: "Rule", f: x => esc(x.rule) }, { h: "n", n: 1, f: x => cell(x.n) },
      { h: "Class shown", n: 1, f: x => pct(x.coverage) }, { h: "Accuracy when shown", n: 1, f: x => `${f3(x.acc)}${x.note ? ` <span class="muted small">(${esc(x.note)})</span>` : ""}` }], rows) +
    `<p class="small">Kaggle no-tumour slices (${esc(nt.n)}; the model has no class for them): a class would be shown for ${pct(nt.coverage.combined)} under the combined rule ` +
    `(${pct(nt.coverage.confidence_only)} confidence only, ${pct(nt.coverage.ood_only)} OOD only).</p>` +
    `<p class="small">Patient-resampled 95% intervals on F-P test: combined coverage ${ciTxt("combined_coverage")}, accuracy when shown ${ciTxt("combined_accepted_accuracy")}, ` +
    `full-coverage accuracy ${ciTxt("full_coverage_accuracy")}. Patient-level accuracy (pre-registered mean-probability rule, no abstention): ` +
    `${f3(r.patient_level.accuracy)} (${esc(r.patient_level.n_patients - r.patient_level.errors)}/${esc(r.patient_level.n_patients)}).</p>`;
}

function dashDataset(d) {
  const c = d.composition || {};
  const rows = Object.entries(c).map(([k, v]) => ({ dataset: k, images: v.n, patients: v.patients ?? "not distributed", classes: Object.entries(v.by_label).map(([a, b]) => `${a} ${b}`).join(", ") }));
  const fp = (d.splits || []).filter(s => s.protocol === "F-P");
  return `<h2>Dataset</h2><p class="muted small">From <code>mritrust dataset-report</code>. Full report: <code>reports/dataset_audit.md</code>.</p>` +
    table([{ h: "Dataset", f: r => esc(r.dataset) }, { h: "Images", n: 1, f: r => cell(r.images) }, { h: "Patients", f: r => esc(r.patients) }, { h: "Images per class", f: r => esc(r.classes) }], rows) +
    (d.decode_check ? `<p class="small">Decode check: ${esc(d.decode_check.checked)} files re-opened, ${esc(d.decode_check.failed)} failed.</p>` : "") +
    figure("class_distribution", "Bar charts of images per class for each dataset", "Images per class and source split.") +
    `<h3>Primary splits (F-P, patient-grouped): leakage checks</h3>` +
    table([{ h: "Split file", f: r => esc(r.file) }, { h: "Train / val / test", f: r => `${esc(r.per_split.train)} / ${esc(r.per_split.val)} / ${esc(r.per_split.test)}` },
      { h: "Patients in >1 split", n: 1, f: r => cell(r.patients_crossing_splits) }, { h: "Near-dup groups in >1 split", n: 1, f: r => cell(r.near_duplicate_groups_crossing_splits) }], fp);
}

function dashSelection(s) {
  return `<h2>Model comparison and selection</h2><p class="muted small">From <code>mritrust select</code>: validation data only; no test metric is read.</p>` +
    table([{ h: "Model", f: r => `<strong>${esc(r.model)}</strong>${r.model === s.selected_model ? ' <span class="tag">selected</span>' : ""}` },
      { h: "Val macro-F1 (mean ± SD, 3 seeds)", n: 1, f: r => pm(r.val_macro_f1_mean, r.val_macro_f1_sd) },
      { h: "Balanced acc.", n: 1, f: r => f3(r.val_balanced_accuracy_mean) }, { h: "Worst-class recall", n: 1, f: r => f3(r.val_min_class_recall_mean) },
      { h: "Val ECE", n: 1, f: r => f3(r.val_ece_mean) }, { h: "Params", n: 1, f: r => (isNum(r.params) ? (r.params / 1e6).toFixed(2) + " M" : "n/a") },
      { h: "CPU ms", n: 1, f: r => (isNum(r.cpu_latency_ms) ? r.cpu_latency_ms.toFixed(0) : "n/a") }], s.table) +
    `<p class="small">Deployed checkpoint: <code>${esc(s.selected_run)}</code>. ${esc(s.caveat)}</p>`;
}

function dashTraining(t, run) {
  const names = Object.keys(t.runs || {});
  const box = $("#db-train");
  box.innerHTML = `<h2>Training curves</h2><p class="muted small">From <code>runs/*/history.csv</code> via <code>mritrust curves</code>. ${esc(t.note || "")}</p>` +
    `<div class="selector"><label for="tc-run">Run</label><select id="tc-run">${names.map(n => `<option${n === run ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></div><div id="tc-out"></div>`;
  const draw = () => {
    const r = t.runs[$("#tc-run").value];
    $("#tc-out").innerHTML = `<p class="small muted">${esc(r.model)}, ${esc(r.protocol)}, seed ${esc(r.seed)}, trained on ${esc(r.device)}; checkpoint from epoch ${esc(r.best_epoch)} (best validation macro-F1).</p>` + trainingCurves(r);
  };
  $("#tc-run").addEventListener("change", draw);
  if (names.length) draw();
}

function dashTest(s, run) {
  const r = (s.runs || []).find(x => x.run === run);
  if (!r) return `<h2>Test performance</h2>` + notice("warn", "The selected run is not in the results summary.");
  const t = r.test, ci = t.ci95 || {};
  const cw = (s.class_wise_seed0 || []).find(x => x.run === run && x.cohort === "F-P");
  const cwRows = cw ? Object.entries(cw.class_wise).map(([c, v]) => ({ c, ...v })) : [];
  const pl = (s.patient_level || []).find(x => x.run === run);
  return `<h2>Held-out test performance of the selected model</h2>` +
    `<p class="muted small">${esc(run)}: evaluated once on ${esc(t.n)} test slices from ${esc(ci.n_clusters)} patients never used for training or selection. 95% CIs bootstrap over patients.</p>` +
    `<div class="facts">` + [["Accuracy", t.accuracy, ci.accuracy], ["Macro-F1", t.macro_f1, ci.macro_f1], ["Balanced accuracy", t.macro_recall, null], ["ROC-AUC (OvR macro)", t.roc_auc_ovr_macro, ci.roc_auc_ovr_macro]]
      .map(([k, v, c]) => `<div class="fact"><span class="k">${k}</span><span class="v">${f3(v)}</span><span class="s">${Array.isArray(c) ? `95% CI ${f3(c[0])}–${f3(c[1])}` : "&nbsp;"}</span></div>`).join("") +
    (pl ? `<div class="fact"><span class="k">Patient-level accuracy</span><span class="v">${f3(pl.accuracy)}</span><span class="s">${esc(pl.patients)} patients (mean slice probability)</span></div>` : "") + `</div>` +
    `<div class="charts"><div class="chartbox"><h3>Confusion matrix (slices)</h3>${confusionTable(s.confusion && s.confusion[run])}</div>` +
    `<div class="chartbox"><h3>ROC curves (one-vs-rest)</h3>${s.roc && s.roc[run] ? rocSVG(s.roc[run]) : "<p class='muted'>n/a</p>"}</div></div>` +
    (cwRows.length ? `<h3 style="margin-top:20px">Per class (one-vs-rest, with 95% CIs)</h3>` + table([{ h: "Class", f: x => esc(x.c) }, { h: "n", n: 1, f: x => cell(x.support) },
      ...["sensitivity", "specificity", "ppv", "roc_auc", "average_precision"].map(k => ({ h: { ppv: "PPV", roc_auc: "ROC-AUC", average_precision: "PR-AUC (AP)" }[k] || k, n: 1,
        f: x => `${f3(x[k])}${x.ci95 && x.ci95[k] ? `<br><span class="muted small">${f3(x.ci95[k][0])}–${f3(x.ci95[k][1])}</span>` : ""}` }))], cwRows) : "") +
    `<p class="small">All protocols, leaky baselines and the source-shift test are on the <a href="#evaluation">Evaluation</a> tab.</p>`;
}

function calTable(c) {
  const rows = [];
  ["val", "test"].forEach(s => ["uncalibrated", "temperature_scaled"].forEach(k => rows.push({ split: s, k, ...c[s][k] })));
  return table([{ h: "Split", f: r => esc(r.split) }, { h: "Scores", f: r => esc(human(r.k)) }, { h: "NLL", n: 1, f: r => f3(r.nll) }, { h: "Brier", n: 1, f: r => f3(r.brier) },
    { h: "ECE", n: 1, f: r => f3(r.ece) }, { h: "Mean conf.", n: 1, f: r => f3(r.mean_confidence) }, { h: "Accuracy", n: 1, f: r => f3(r.accuracy) }], rows);
}

function dashCalibration(r) {
  const c = r.calibration;
  return `<h2>Calibration</h2><p class="muted small">From <code>mritrust reliability</code>. Temperature fitted on validation: T = ${f3(r.temperature, 3)}. ECE: top-label, 15 equal-width bins. The validation rows after scaling are in-sample; read the test rows.</p>` +
    calTable(c) +
    `<div class="charts" style="margin-top:16px"><div class="chartbox"><h3>Test, uncalibrated</h3>${reliabilitySVG(c.test.uncalibrated.reliability)}</div>` +
    `<div class="chartbox"><h3>Test, temperature-scaled</h3>${reliabilitySVG(c.test.temperature_scaled.reliability)}</div></div>` +
    `<p class="muted small">Bars below the dashed diagonal are over-confident bins. Most test slices sit in the top bin, so the diagram mostly reflects a few dozen uncertain slices.</p>`;
}

function dashAbstention(r) {
  const a = r.abstention, rc = r.risk_coverage;
  return `<h2>Abstention (selective prediction)</h2><p class="muted small">${esc(a.rule.rule)}; threshold τ = ${f3(a.rule.threshold)} on the calibrated top-class probability, chosen on validation.</p>` +
    `<div class="facts"><div class="fact"><span class="k">Test coverage</span><span class="v">${pct(a.test.coverage)}</span><span class="s">${esc(a.test.n_abstained)} of ${esc(a.test.n)} slices withheld</span></div>` +
    `<div class="fact"><span class="k">Accuracy when answering</span><span class="v">${pct(a.test.selective_accuracy)}</span><span class="s">vs ${pct(a.test.full_coverage_accuracy)} answering everything</span></div>` +
    `<div class="fact"><span class="k">Accuracy on withheld</span><span class="v">${pct(a.test.accuracy_on_abstained)}</span><span class="s">${esc(a.test.n_abstained)} withheld slices</span></div></div>` +
    `<div class="charts"><div class="chartbox"><h3>Risk–coverage</h3>${lineChart([{ name: "test", x: rc.test.coverage, y: rc.test.risk }, { name: "validation", x: rc.val.coverage, y: rc.val.risk, dash: true }],
      { xl: "Coverage (share answered, most confident first)", yl: "Error rate among answered", ymin: 0, marks: [{ x: a.test.coverage, label: "τ on test" }], label: "Risk-coverage curves" })}</div>` +
    `<div class="chartbox"><h3>Per class (test)</h3>${table([{ h: "Class", f: x => esc(x[0]) }, { h: "n", n: 1, f: x => cell(x[1].n) }, { h: "Coverage", n: 1, f: x => f3(x[1].coverage) }, { h: "Selective acc.", n: 1, f: x => f3(x[1].selective_accuracy) }],
      Object.entries(a.test_per_class))}</div></div>`;
}

function dashOOD(r) {
  const det = r.ood_detection, sets = Object.keys(det);
  const rows = [];
  sets.forEach(s => Object.entries(det[s]).forEach(([k, m]) => rows.push({ set: s, score: k, ...m })));
  const h = r.ood_histograms && r.ood_histograms.mahalanobis_log10;
  const groups = h ? Object.fromEntries(Object.entries(h).filter(([k]) => !["edges", "threshold", "clipped_to_range"].includes(k))) : null;
  const dm = r.deployed_decisions || {};
  return `<h2>Out-of-distribution behaviour</h2><p class="muted small">In-distribution reference: the F-P test split. Thresholds are the 95th percentile of validation scores, fixed before any OOD set was scored. The deployed detector (Mahalanobis on the penultimate embedding) was chosen in advance; the others are for comparison.</p>` +
    `<h3>What the app does with each kind of input</h3>` +
    table([{ h: "Input set", f: x => esc(x[0]) }, { h: "n", n: 1, f: x => cell(x[1].n) }, { h: "OOD-flagged", n: 1, f: x => pct(x[1].ood_flagged) },
      { h: "Withheld (low conf.)", n: 1, f: x => pct(x[1].abstained_low_confidence) }, { h: "Class shown", n: 1, f: x => `<strong>${pct(x[1].would_show_a_class)}</strong>` }], Object.entries(dm)) +
    `<p class="small">A tumour-free slice that passes both checks is still labelled with a tumour type. That is why the app never presents its output as a diagnosis.</p>` +
    (groups ? `<div class="chartbox wide"><h3>Mahalanobis score distributions</h3>${histChart(h.edges, groups, { xl: "log10 Mahalanobis distance (higher = less like the training slices); values beyond the axis are counted in the end bins", yl: "Share of set", marks: [{ x: h.threshold, label: "threshold" }], w: 720, h: 300, label: "Histogram of OOD scores per input set" })}</div>` : "") +
    `<details class="more"><summary>Detection metrics for all scores</summary>` +
    table([{ h: "OOD set", f: x => esc(x.set) }, { h: "Score", f: x => esc(x.score) + (x.score === "mahalanobis" ? " (deployed)" : "") }, { h: "AUROC", n: 1, f: x => f3(x.auroc) },
      { h: "FPR@95% TPR", n: 1, f: x => f3(x.fpr_id_at_95tpr_ood) }, { h: "Flagged (ID test)", n: 1, f: x => f3(x.flagged_id) }, { h: "Flagged (OOD)", n: 1, f: x => f3(x.flagged_ood) }], rows) + `</details>`;
}

function dashErrors(e) {
  const pc = Object.entries(e.per_class).map(([c, v]) => ({ c, ...v }));
  const h = e.confidence_hist;
  return `<h2>Error analysis</h2><p class="muted small">From <code>mritrust errors</code>: ${esc(e.n_errors)} errors among ${esc(e.n)} test slices of <code>${esc(e.run)}</code>.</p>` +
    table([{ h: "Class", f: x => esc(x.c) }, { h: "Support", n: 1, f: x => cell(x.support) }, { h: "Missed (FN)", n: 1, f: x => cell(x.false_negatives) },
      { h: "Missed as", f: x => esc(Object.entries(x.fn_predicted_as).map(([a, b]) => `${a} ${b}`).join(", ") || "–") },
      { h: "False positives", n: 1, f: x => cell(x.false_positives) }, { h: "FP true labels", f: x => esc(Object.entries(x.fp_true_labels).map(([a, b]) => `${a} ${b}`).join(", ") || "–") }], pc) +
    `<p class="small">${esc(e.patients.patients_with_any_error)} of ${esc(e.patients.test_patients)} test patients have an error; the 3 patients with the most errors hold ${pct(e.patients.share_of_errors_in_top3_patients, 0)} of them. ` +
    (e.abstention ? `With the deployed abstention rule, ${esc(e.abstention.errors_withheld)} errors are withheld and <strong>${esc(e.abstention.errors_passing_abstention)} would still be shown</strong> (calibrated confidence ≥ τ ${f3(e.abstention.tau)}); ${esc(e.abstention.correct_withheld)} correct predictions are withheld.` : "") + `</p>` +
    (h ? `<div class="chartbox wide"><h3>Confidence of correct vs wrong test predictions</h3>${histChart(h.edges, { correct: h.correct, wrong: h.wrong }, { xl: "Top-class softmax probability (uncalibrated)", yl: "Share", w: 720, h: 240, label: "Confidence histograms for correct and wrong predictions" })}</div>` : "") +
    figure("misclassified", "Grid of misclassified test MRI slices with Grad-CAM overlays", "Most confident test errors, with Grad-CAM for the (wrong) predicted class. Figshare dataset, CC BY 4.0.");
}

function dashXai(x) {
  const p = x.perturbation || {};
  return `<h2>Explainability checks</h2><p class="muted small">From <code>mritrust xai-checks</code> on ${esc(x.n_images)} validation images (${esc(x.images)}), plus the randomisation sanity checks and mask comparison.</p>` +
    table([{ h: "Check", f: r => esc(r[0]) }, { h: "Result", f: r => r[1] }, { h: "Reading", f: r => esc(r[2]) }], [
      ["Class contrast", `mean Spearman between class maps ${f3(x.class_contrast_spearman.mean)}`, "Near 1 would mean the map ignores which class is asked about."],
      ...Object.entries(p).map(([k, v]) => [`Perturbation: ${k}`, `map Spearman ${f3(v.spearman.mean)}; predictions flipped ${pct(v.prediction_flip_rate)}`, "Small, label-preserving changes."]),
      ["Border band", `energy ${pct(x.border.energy.mean)} vs area ${pct(x.border.area)}`, "Lower than area = little attention on image edges."],
      ["Background", `energy ${pct(x.background.energy.mean)} vs area ${pct(x.background.area.mean)}`, "Share of the map outside the head."],
    ]) +
    `<div class="charts">${figure("sanity_cascade", "Cascading parameter randomisation results", "Randomising weights from the output layer down destroys the maps: they depend on the trained model.")}` +
    `${figure("gradcam_examples", "Grad-CAM examples with expert tumour outlines", "Grad-CAM vs expert tumour masks on test slices (Figshare, CC BY 4.0).")}</div>` +
    `<p class="small">Grad-CAM is a coarse (7×7) attribution, not a segmentation, and not evidence of radiologist-like reasoning. Full report: <code>reports/explainability/EXPLAINABILITY.md</code>.</p>`;
}

/* ---------------- Methodology ---------------- */
async function loadMethodology() {
  const root = $("#tab-methodology");
  root.innerHTML = spinner("Loading configuration…");
  let m;
  try { m = await fetchJSON("/api/methodology"); }
  catch (e) { root.innerHTML = notice("err", `Could not load the methodology: ${esc(e.message)}`); return; }
  const c = m.config, man = m.manifest || {}, pre = man.preprocessing || {};
  const kv = obj => `<dl class="kv">${Object.entries(obj || {}).map(([k, v]) => `<dt>${esc(human(k))}</dt><dd>${typeof v === "object" ? esc(JSON.stringify(v)) : esc(v)}</dd>`).join("")}</dl>`;
  root.innerHTML = `<h2 style="margin-top:28px">Methodology</h2>` +
    prov("pre", "parameters below are read from <code>configs/default.yaml</code> and <code>artifacts/model_manifest.json</code>, the files the pipeline actually uses.") +
    `<div class="method">
    <section><h3>1. Data source</h3><p>Primary: Figshare brain tumor dataset (Cheng et al. 2015/2016), ${esc(man.dataset && man.dataset.version)}, ${esc(man.dataset && man.dataset.licence)}: 3,064 T1-weighted contrast-enhanced 2-D slices from 233 patients with glioma, meningioma or pituitary tumour, with expert tumour masks and real patient IDs. The popular 4-class Kaggle dataset (7,200 images) was audited and used to measure leakage, not as the primary benchmark.</p></section>
    <section><h3>2. Dataset audit</h3><p>Exact duplicates (pixel MD5), near-duplicates (pHash Hamming ≤ ${esc(c.audit.phash_hamming_max)} and NCC ≥ ${esc(c.audit.ncc_min)} over 8 rotations/flips), Kaggle→Figshare provenance linkage and patient overlap. See the <a href="#audit">Dataset audit</a> tab.</p></section>
    <section><h3>3. Split strategy</h3><p>Patient-grouped, class-stratified train/validation/test (test ${pct(c.split.test_frac, 0)}, validation ${pct(c.split.val_frac, 0)}), three seeds. Split files are pinned by SHA-256 and verified before every run. Deployed split: <code>${esc(man.split && man.split.file)}</code> (${esc(man.split && JSON.stringify(man.split.n))}).</p>${table([{ h: "Protocol", f: r => esc(r[0]) }, { h: "Purpose", f: r => esc(r[1]) }], Object.entries(m.protocols))}</section>
    <section><h3>4. Preprocessing (identical in training, evaluation and the app)</h3>${kv(pre)}</section>
    <section><h3>5. Model and training</h3><p>Deployed: <strong>${esc(man.architecture)}</strong> (${esc(man.model_name)} v${esc(man.model_version)}), selected on validation macro-F1 among SmallCNN, frozen ResNet-18, fine-tuned ResNet-18 and EfficientNet-B0 (<a href="#dashboard">Dashboard</a>).</p>${kv(c.train)}<p class="small">Training augmentation (training batches only): random resized crop (scale 0.8–1.0), horizontal flip, ±10° rotation, ±5% translation, ±15% brightness/contrast.</p></section>
    <section><h3>6. Evaluation</h3><p>The test split is evaluated once per run with the validation-selected checkpoint. Reported: accuracy, balanced accuracy, macro/weighted F1, per-class sensitivity, specificity, PPV, NPV, ROC-AUC and PR-AUC, confusion matrices, patient-level results (mean slice probability), and 95% cluster-bootstrap CIs over patients. Shortcut baselines use only metadata, intensity statistics or 8×8 thumbnails.</p></section>
    <section><h3>7. Calibration, abstention and OOD</h3><p>Temperature scaling (T = ${f3(man.calibration && man.calibration.temperature)}) fitted on validation; abstention below a calibrated confidence of ${f3(man.abstention && man.abstention.threshold)} (${esc(man.abstention && man.abstention.rule)}); OOD flag when the ${esc(man.ood && man.ood.method)} exceeds ${f3(man.ood && man.ood.threshold, 0)} (${esc(man.ood && man.ood.threshold_rule)}).</p></section>
    <section><h3>8. Explainability</h3><p>Grad-CAM at the last convolutional stage for the reported or selected class. Validated by parameter and label randomisation (Adebayo et al. 2018), class-contrast, perturbation stability, border/background focus and overlap with expert masks against a centre-prior baseline.</p></section>
    <section><h3>9. Limitations</h3><ul>${(man.known_limitations || []).map(l => `<li>${esc(l)}</li>`).join("")}</ul></section>
    </div>` + figure("preprocessing", "Preprocessing steps applied to one MRI slice", "Preprocessing before/after, and three training-time augmentations (Figshare, CC BY 4.0).");
}
