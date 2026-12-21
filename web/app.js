const $ = (s) => document.querySelector(s);
const SEV = { open: "critical", short: "critical", spur: "major", spurious_copper: "major", mousebite: "minor", pin_hole: "minor" };
const COLOR = { critical: "#c2372e", major: "#d98a1c", minor: "#3a78b5" };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let current = null, selected = null, img = null;

document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav button, .tab").forEach((x) => x.classList.remove("on"));
  b.classList.add("on"); $("#" + b.dataset.tab).classList.add("on");
  if (b.dataset.tab === "log") loadLog();
});

async function init() {
  const h = await fetch("/api/health").then((r) => r.json());
  $("#status").textContent = `${h.backend} · ${h.model}`;
  const names = await fetch("/api/samples").then((r) => r.json());
  $("#sample").innerHTML = names.map((n) => `<option>${n}</option>`).join("");
}

function draw() {
  const c = $("#canvas"), g = c.getContext("2d");
  if (!img) return;
  c.width = img.width; c.height = img.height;
  g.drawImage(img, 0, 0);
  (current?.defects || []).forEach((d, i) => {
    const [x1, y1, x2, y2] = d.box, col = COLOR[SEV[d.label]];
    g.lineWidth = i === selected ? 4 : 2; g.strokeStyle = col;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.fillStyle = col; g.fillRect(x1, y1 - 16, 22, 16);
    g.fillStyle = "#fff"; g.font = "12px sans-serif"; g.fillText(i + 1, x1 + 5, y1 - 4);
  });
}

$("#run").onclick = async () => {
  const fd = new FormData(), t = $("#ftest").files[0], r = $("#ftemp").files[0];
  fd.append("line", $("#line").value);
  if (t && r) { fd.append("test", t); fd.append("template", r); } else fd.append("sample", $("#sample").value);
  $("#run").disabled = true;
  const res = await fetch("/api/inspect", { method: "POST", body: fd });
  $("#run").disabled = false;
  if (!res.ok) { alertBox((await res.json()).detail); return; }
  current = await res.json(); selected = null;
  img = new Image();
  img.onload = draw;
  img.src = t && r ? URL.createObjectURL(t) : `/api/samples/${$("#sample").value}/test.png`;
  $("#count").textContent = `${current.defects.length} at score ≥ ${current.threshold}`;
  $("#findings").innerHTML = current.defects.map((d, i) =>
    `<li data-i="${i}"><span>${i + 1}. ${d.label.replace("_", " ")}</span><span><span class="sev ${SEV[d.label]}">${SEV[d.label]}</span> ${d.score.toFixed(2)}</span></li>`).join("");
  $("#findings").querySelectorAll("li").forEach((li) => li.onclick = () => pick(+li.dataset.i));
  $("#detail").classList.add("hidden");
};

function alertBox(msg) { $("#report").innerHTML = `<div class="warn">${esc(msg)}</div>`; }

function pick(i) {
  selected = i; draw();
  $("#findings").querySelectorAll("li").forEach((li) => li.classList.toggle("on", +li.dataset.i === i));
  const [x1, y1, x2, y2] = current.defects[i].box;
  $("#panel").src = `/api/panel/${current.inspection_id}?x1=${x1}&y1=${y1}&x2=${x2}&y2=${y2}`;
  $("#detail").classList.remove("hidden"); $("#report").innerHTML = "";
}

$("#canvas").onclick = (e) => {
  if (!current) return;
  const c = $("#canvas"), k = c.width / c.clientWidth, x = e.offsetX * k, y = e.offsetY * k;
  const i = current.defects.findIndex((d) => x >= d.box[0] && x <= d.box[2] && y >= d.box[1] && y <= d.box[3]);
  if (i >= 0) pick(i);
};

$("#describe").onclick = async () => {
  const d = current.defects[selected];
  $("#describe").disabled = true; $("#report").innerHTML = `<p class="muted">The VLM is reading the panels…</p>`;
  const res = await fetch("/api/report", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ inspection_id: current.inspection_id, box: d.box, label: d.label, score: d.score, evidence: d.evidence, variant: $("#variant").value }) });
  $("#describe").disabled = false;
  const j = await res.json();
  if (!res.ok) return alertBox(j.detail);
  if (!j.valid) return alertBox("The model returned output that does not fit the schema: " + j.raw);
  const r = j.report, agree = r.defect_type === d.label;
  $("#report").innerHTML = `<div class="report"><dl>
    <dt>Defect type</dt><dd><b>${esc(r.defect_type)}</b> <span class="${agree ? "agree" : "disagree"}">${agree ? "agrees with detector" : "disagrees with detector (" + esc(d.label) + ")"}</span></dd>
    <dt>Copper change</dt><dd>${esc(r.copper_change)}</dd>
    <dt>Severity</dt><dd><span class="sev ${esc(r.severity)}">${esc(r.severity)}</span></dd>
    <dt>Visual evidence</dt><dd>${esc(r.visual_evidence)}</dd>
    <dt>Recommended action</dt><dd>${esc(r.recommended_action)}</dd>
    <dt>Model confidence</dt><dd>${esc(r.confidence)}</dd></dl>
    <p class="muted">${esc(j.model)} · ${j.seconds}s · for engineer review, not a pass/fail decision</p></div>`;
};

$("#askform").onsubmit = async (e) => {
  e.preventDefault();
  const q = $("#question").value.trim(); if (!q) return;
  $("#answer").innerHTML = `<p class="muted">Thinking…</p>`;
  const j = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) }).then((r) => r.json());
  const src = (j.sources || []).map((s) => `<div class="source"><span class="chip">${esc(s.id)}</span><b>${esc(s.title)}</b><br>${esc(s.text)}</div>`).join("");
  if (!j.answer) { $("#answer").innerHTML = `<div class="answer"><div class="warn">${esc(j.error)}</div>${src}</div>`; return; }
  $("#answer").innerHTML = `<div class="answer">${esc(j.answer)} ${(j.citations || []).map((c) => `<span class="chip">${esc(c)}</span>`).join("")}
    ${j.insufficient_evidence ? `<div class="warn">The sources do not fully answer this question.</div>` : ""}
    ${!j.insufficient_evidence && !(j.citations || []).length ? `<div class="warn">No valid source supports this answer. Check it before acting on it.</div>` : ""}
    ${j.dropped_citations?.length ? `<div class="warn">Removed citations that do not exist: ${esc(j.dropped_citations.join(", "))}</div>` : ""}
    ${src}<p class="muted">${j.seconds}s</p></div>`;
};
document.querySelectorAll(".examples button").forEach((b) => b.onclick = () => { $("#question").value = b.textContent; $("#askform").requestSubmit(); });

async function loadLog() {
  const j = await fetch("/api/log").then((r) => r.json());
  const max = Math.max(...j.stats.map((s) => s.defects));
  $("#bars").innerHTML = j.stats.map((s) => `<div class="bar"><span>${s.group.replace("_", " ")}</span><i style="width:${100 * s.defects / max}%"></i><b>${s.defects}</b></div>`).join("")
    + `<p class="muted">${j.range[0]?.slice(0, 10)} to ${j.range[1]?.slice(0, 10)}</p>`;
  $("#recent").innerHTML = "<tr><th>#</th><th>Image</th><th>Line</th><th>Shift</th><th>Time</th><th>Defects</th></tr>" +
    j.recent.map((r) => `<tr><td>${r.id}</td><td>${esc(r.image)}</td><td>${r.line}</td><td>${r.shift}</td><td>${r.inspected_at}</td><td>${r.defects}</td></tr>`).join("");
  const res = await fetch("/api/results").then((r) => r.json());
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const cards = [];
  if (res.detector_test) {
    const o = res.detector_test["official_iou_0.33"], s = res.detector_test["strict_iou_0.5"];
    cards.push(`<div><h4>Detector · DeepPCB test, ${res.detector_test.images} images</h4><table>
      <tr><th></th><th>mAP</th><th>Precision</th><th>Recall</th><th>F-score</th></tr>
      <tr><td>IoU &gt; 0.33 (official)</td><td>${pct(o.mAP)}</td><td>${pct(o.precision)}</td><td>${pct(o.recall)}</td><td>${pct(o.f_score)}</td></tr>
      <tr><td>IoU &gt; 0.5</td><td>${pct(s.mAP)}</td><td>${pct(s.precision)}</td><td>${pct(s.recall)}</td><td>${pct(s.f_score)}</td></tr></table></div>`);
  }
  Object.entries(res).filter(([k]) => k.startsWith("reports_")).forEach(([k, v]) => cards.push(
    `<div><h4>VLM reports · ${esc(v.model)} · ${v.n} findings</h4><table><tr><th>Prompt</th><th>Valid JSON</th><th>Accuracy</th><th>Median s</th></tr>` +
    Object.entries(v.variants).map(([n, e]) => `<tr><td>${n}</td><td>${pct(e.valid_json)}</td><td>${pct(e.accuracy)}</td><td>${e.median_seconds}</td></tr>`).join("") +
    `<tr><td>detector alone</td><td>–</td><td>${pct(v.detector_accuracy_same_set)}</td><td></td></tr></table></div>`));
  Object.entries(res).filter(([k]) => k.startsWith("assistant_")).forEach(([k, v]) => {
    const s = v.summary;
    cards.push(`<div><h4>Assistant · ${esc(v.model)} · ${s.all.n} questions</h4><table><tr><th></th><th>Correct</th><th>Cited</th></tr>` +
      ["procedure", "log", "unanswerable", "lang_zh"].filter((g) => s[g]).map((g) => `<tr><td>${g}</td><td>${pct(s[g].correct)}</td><td>${pct(s[g].cited)}</td></tr>`).join("") +
      `</table><p class="muted">Invented citations removed: ${s.invented_citations_total}</p></div>`);
  });
  $("#results").innerHTML = cards.join("") || `<p class="muted">Run the scripts in eval/ to fill this in.</p>`;
}
init();
