const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null ? "–" : Math.round(x * 100));
const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.style.display = "block"; setTimeout(() => (t.style.display = "none"), 3500); };

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(body?.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : r.statusText);
  return body;
}
const postJSON = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

// ---------- tabs ----------
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button, .tab").forEach((x) => x.classList.remove("active"));
  b.classList.add("active"); $("#" + b.dataset.tab).classList.add("active");
  ({ results: loadResults, bias: loadBias, audit: loadAudit })[b.dataset.tab]?.();
}));

// ---------- jobs ----------
let JOBS = [];
async function loadJobs() {
  JOBS = await api("/api/jobs");
  $("#jobList").innerHTML = JOBS.length ? JOBS.map((j) => `
    <div class="job"><h3>#${j.id} ${esc(j.title)}</h3>
      <span class="pill ${j.status}">${j.status}</span><span class="pill">${j.applicants} applicants</span>
      <span class="pill">${j.slots} slot(s)</span>${j.location_state ? `<span class="pill">${esc(j.location_state)}</span>` : ""}
      <div class="muted" style="margin-top:4px">${j.requirements.map((r) => `${r.kind === "nice" ? "○" : "●"} ${esc(r.text)}`).join("<br>")}</div>
      ${j.knockouts.length ? `<div style="margin-top:4px">${j.knockouts.map((k) => `<span class="badge b-info">knockout: ${esc(k.type)} ${esc(k.value)}${k.state ? " " + esc(k.state) : ""}</span>`).join("")}</div>` : ""}
    </div>`).join("") : `<p class="muted">No openings yet. Run <code>python -m scripts.seed_demo</code> or post one.</p>`;
  const open = JOBS.filter((j) => j.status === "open");
  $("#applyJob").innerHTML = open.map((j) => `<option value="${j.id}">#${j.id} ${esc(j.title)}</option>`).join("") || `<option value="">No open jobs</option>`;
  const all = JOBS.map((j) => `<option value="${j.id}">#${j.id} ${esc(j.title)} (${j.status})</option>`).join("");
  for (const id of ["#resJob", "#biasJob"]) { const cur = $(id).value; $(id).innerHTML = all; if (cur) $(id).value = cur; }
  const cur = $("#auditJob").value; $("#auditJob").innerHTML = `<option value="">All</option>` + all; $("#auditJob").value = cur;
}

$("#jobForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const requirements = f.get("requirements").split("\n").map((s) => s.trim()).filter(Boolean)
    .map((s) => (s.toLowerCase().startsWith("nice:") ? { text: s.slice(5).trim(), kind: "nice" } : { text: s, kind: "must" }));
  const knockouts = f.get("knockouts").split("\n").map((s) => s.trim().split(/\s+/)).filter((p) => p[0])
    .map(([type, value, state]) => ({ type, value: type === "citizenship" ? "US Citizen" : type === "min_years" ? Number(value) : value, state: state || null }));
  try {
    await postJSON("/api/jobs", { title: f.get("title"), description: f.get("description"), location_state: f.get("location_state") || null,
      slots: Number(f.get("slots")), requirements, knockouts });
    e.target.reset(); toast("Job created"); loadJobs();
  } catch (err) { toast(err.message); }
});

// ---------- apply ----------
$("#applyForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const job = f.get("job"); f.delete("job");
  f.set("ai_notice_ack", e.target.ai_notice_ack.checked || e.target.accommodation_requested.checked);
  f.set("accommodation_requested", e.target.accommodation_requested.checked);
  for (const k of ["gender", "race_ethnicity", "age_band", "veteran", "disability"]) if (!f.get(k)) f.delete(k);
  try {
    const r = await api(`/api/jobs/${job}/apply`, { method: "POST", body: f });
    $("#applyMsg").innerHTML = `<p>Application received. Your reference is <b>${esc(r.code)}</b>. It appears in the Ranking tab after the recruiter runs Close &amp; screen.</p>`;
    e.target.reset(); loadJobs();
  } catch (err) { toast(err.message); }
});

// ---------- results ----------
const bar = (label, v, cls = "") => `<div class="bar ${cls}"><span>${label}</span><div><i style="width:${pct(v)}%"></i></div><b>${pct(v)}</b></div>`;
const sem01 = (s) => Math.max(0, Math.min(1, (s - 0.55) / 0.25));  // same fixed mapping as scoring.py

function highlight(text, line) {
  const t = esc(text), l = esc(line || "");
  return l && t.includes(l) ? t.replace(l, `<mark>${l}</mark>`) : t;
}

function renderCand(c) {
  const s = c.scores, llm = c.llm || {};
  const byReq = {};
  for (const e of c.evidence) byReq[e.requirement] = e;
  const verdicts = llm.requirements || [];
  const chunkById = Object.fromEntries(c.evidence.map((e) => [e.chunk_id, e]));
  const reqHtml = (verdicts.length ? verdicts : Object.values(byReq).map((e) => ({ requirement: e.requirement, met: null, evidence_chunk_id: e.chunk_id, note: "" })))
    .map((v) => {
      const ev = chunkById[v.evidence_chunk_id] || byReq[v.requirement];
      return `<div class="req"><span>${v.met === true ? "✅" : v.met === false ? "❌" : "•"}</span>
        <div><b>${esc(v.requirement)}</b> <span class="muted">${esc(v.note || "")}${ev ? ` · similarity ${ev.similarity.toFixed(2)}` : ""}</span></div>
        ${ev ? `<div class="chunk"><b>${esc(ev.header)}</b>\n${highlight(ev.chunk_text, ev.matched_text)}</div>` : ""}</div>`;
    }).join("");
  const cls = c.recommended ? "rec" : c.knockout_pass === false ? "ko" : "";
  const liveCls = c.source === "upload" ? " live" : "";
  return `<div class="cand ${cls}${liveCls}" data-id="${c.candidate_id}">
    <div class="cand-head">
      <div class="rank">${c.rank ?? "–"}</div>
      <div><div class="code">${esc(c.code)}</div><div class="muted">${c.total_years} yrs · ${esc(c.status)}</div>
        ${c.source === "upload" ? `<span class="pill live">live upload</span>` : ""}${c.recommended ? `<span class="pill open">recommended</span>` : ""}${c.decision ? `<span class="pill">${esc(c.decision.decision)}</span>` : ""}</div>
      <div>${(c.badges || []).map((b) => `<span class="badge b-${b.status}" title="${esc(b.detail)}">${esc(b.check)}</span>`).join("")}
        ${c.knockout_reasons?.length ? `<div class="flag" style="font-size:12px">⚠ ${c.knockout_reasons.map(esc).join("; ")}</div>` : ""}
        ${llm.summary ? `<div class="muted" style="font-size:12px;margin-top:4px">${esc(llm.summary)}</div>` : ""}</div>
      <div class="bars">${s.final != null ? bar("final", s.final, "final") : ""}${bar("semantic", sem01(s.semantic))}
        ${s.llm != null ? bar(llm.scored_by === "fallback" ? "rubric" : "LLM", s.llm / 100) : ""}${s.verification != null ? bar("verified", s.verification) : ""}</div>
    </div>
    <div class="cand-body">
      <div class="cols">
        <div><h3>Requirement evidence</h3>${reqHtml}</div>
        <div>
          <h3>Strengths</h3><ul>${(llm.strengths || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li class='muted'>–</li>"}</ul>
          <h3>Gaps / what's missing</h3><ul>${(llm.gaps || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li class='muted'>–</li>"}</ul>
          <h3>Verification</h3>${(c.badges || []).map((b) => `<div><span class="badge b-${b.status}">${esc(b.status)}</span>${esc(b.check)}: ${esc(b.detail)}</div>`).join("") || "<p class='muted'>Not in shortlist</p>"}
          <h3 style="margin-top:8px">Credentials</h3>${c.credentials.map((x) => `<span class="badge b-info">${esc(x.name)}${x.state ? " " + esc(x.state) : ""}${x.expires ? " exp " + esc(x.expires.slice(0, 7)) : ""}</span>`).join("") || "<span class='muted'>none found</span>"}
          <p class="muted" style="font-size:12px">Scored by: ${esc(llm.scored_by || "semantic only")} · ${esc(llm.rubric_version || "")} · embeddings: ${esc(c.versions?.embedding)}</p>
        </div>
      </div>
      <div class="actions">
        <input placeholder="Your name (reviewer)" class="reviewer">
        <input placeholder="Reason (required)" class="reason">
        <button class="advance primary">Advance</button><button class="reject">Reject</button>
        <button class="reveal">Reveal identity</button><span class="identity muted"></span>
      </div>
      ${c.decision ? `<p class="muted">Decision: <b>${esc(c.decision.decision)}</b> by ${esc(c.decision.reviewer)} — "${esc(c.decision.reason)}"${c.decision.overrode_ai ? " (overrode AI recommendation)" : ""}</p>` : ""}
    </div></div>`;
}

async function loadResults() {
  await loadJobs();
  const jobId = $("#resJob").value; if (!jobId) { $("#resultList").innerHTML = ""; return; }
  const data = await api(`/api/jobs/${jobId}/results`);
  const short = data.results.filter((r) => r.shortlisted), rest = data.results.filter((r) => !r.shortlisted);
  $("#resultList").innerHTML = !data.results.length ? `<p class="muted">No results yet. Close the opening to run screening.</p>` :
    `<h2>Shortlist (${short.length})</h2>${short.map(renderCand).join("")}
     ${data.human_review.length ? `<h2>Human review (accommodation requested)</h2><p>${data.human_review.map((h) => esc(h.code)).join(", ")}</p>` : ""}
     ${rest.length ? `<details><summary>Below shortlist cut-off (${rest.length}) — semantic score only</summary>${rest.map(renderCand).join("")}</details>` : ""}`;
}

$("#resJob").addEventListener("change", loadResults);
$("#closeBtn").addEventListener("click", async () => {
  const jobId = $("#resJob").value; if (!jobId) return;
  $("#closeBtn").disabled = true; $("#runMsg").textContent = "Screening… (search → verify → LLM rerank)";
  try {
    const s = await api(`/api/jobs/${jobId}/close`, { method: "POST" });
    $("#runMsg").textContent = `${s.applicants} applicants · top-k ${s.shortlist_k} · ${s.recommended} recommended · ${s.llm_scored} LLM-scored`;
    loadResults();
  } catch (err) { toast(err.message); $("#runMsg").textContent = ""; }
  $("#closeBtn").disabled = false;
});

$("#reopenBtn").addEventListener("click", async () => {
  const jobId = $("#resJob").value; if (!jobId) return;
  try { await api(`/api/jobs/${jobId}/reopen`, { method: "POST" }); toast("Opening is accepting applications again"); loadResults(); }
  catch (err) { toast(err.message); }
});

$("#resultList").addEventListener("click", async (e) => {
  const card = e.target.closest(".cand"); if (!card) return;
  if (e.target.closest(".cand-head")) { card.classList.toggle("open"); return; }
  const id = card.dataset.id, reviewer = $(".reviewer", card).value.trim(), reason = $(".reason", card).value.trim();
  try {
    if (e.target.matches(".reveal")) {
      if (!reviewer) return toast("Enter your name: reveals are audit-logged");
      const r = await postJSON(`/api/candidates/${id}/reveal`, { reviewer, purpose: reason || "Interview scheduling" });
      $(".identity", card).textContent = `${r.name || "(name not detected)"} · ${(r.emails || []).join(", ")}`;
    } else if (e.target.matches(".advance, .reject")) {
      const r = await postJSON(`/api/candidates/${id}/decision`, { decision: e.target.matches(".advance") ? "advance" : "reject", reviewer, reason });
      toast(`${r.code}: ${r.status}${r.overrode_ai ? " (override logged)" : ""}`); loadResults();
    }
  } catch (err) { toast(err.message); }
});

// ---------- bias ----------
async function loadBias() {
  await loadJobs();
  const jobId = $("#biasJob").value; if (!jobId) return;
  const r = await api(`/api/jobs/${jobId}/bias?stage=${$("#biasStage").value}`);
  $("#biasOut").innerHTML = `<p class="muted">${r.applicants} applicants · ${esc(r.note)}</p><div class="biasgrid">` + r.attributes.map((a) => `
    <div class="card"><h3>${esc(a.attribute)} ${a.any_significant ? `<span class="flag">⚠ adverse impact (significant)</span>` : a.any_flag ? `<span class="warnflag">◔ below 4/5 — not statistically significant, monitor</span>` : `<span class="okflag">✓ no adverse impact</span>`}</h3>
    <table><tr><th>Group</th><th>Applied</th><th>Selected</th><th>Rate</th><th>Impact ratio</th><th>p-value</th></tr>
    ${Object.entries(a.groups).map(([g, v]) => `<tr><td>${esc(g)}${v.small_sample ? " <span class='muted'>(n&lt;5)</span>" : ""}</td>
      <td>${v.applicants}</td><td>${v.selected}</td><td>${pct(v.rate)}%</td>
      <td>${v.impact_ratio == null ? "–" : `<div class="ratio ${v.flag ? "bad" : ""}"><i style="width:${Math.min(100, v.impact_ratio * 100)}%"></i></div>${v.impact_ratio}`}</td>
      <td>${v.p_value == null ? "–" : v.p_value}</td></tr>`).join("")}
    </table></div>`).join("") + "</div>";
}
$("#biasJob").addEventListener("change", loadBias);
$("#biasStage").addEventListener("change", loadBias);

// ---------- audit ----------
async function loadAudit() {
  const jobId = $("#auditJob").value;
  $("#auditCsv").href = "/api/audit/export.csv" + (jobId ? `?job_id=${jobId}` : "");
  const rows = await api("/api/audit" + (jobId ? `?job_id=${jobId}` : ""));
  $("#auditOut").innerHTML = `<table><tr><th>Time</th><th>Actor</th><th>Action</th><th>Job</th><th>Subject</th><th>Details</th></tr>
    ${rows.map((a) => `<tr><td>${new Date(a.ts).toLocaleString()}</td><td>${esc(a.actor)}</td><td>${esc(a.action)}</td><td>${a.job_id ?? ""}</td>
      <td>${esc(a.subject ?? "")}</td><td><code>${esc(JSON.stringify(a.details))}</code></td></tr>`).join("")}</table>`;
}
$("#auditJob").addEventListener("change", loadAudit);

loadJobs();
