/** Two-tab confirmation UI.
 *  "Proposals" — review and edit proposals from anchored clusters.
 *  "Final check" — person-centric last look before anything is written to Immich
 *  (the only write path; development safety = no write-scoped API key configured).
 *  Behavioral source: branch prototype/ui-two-tabs (ticket 02 verdict).
 */

const API_BASE = "";
let state = {
  view: "proposals", // "proposals" | "final"
  clusters: [],
  activeDay: null,
  activeKey: null, // "window:cluster" — cluster numbers repeat across windows
  evidence: [],
  evidenceLoading: false,
  assignment: null,
  people: [],
  configKnobs: null,
  immichUrl: "",
  showLabeled: false, // queue hides fully-labeled and decided groups unless asked
  showIgnored: false, // grid hides ignored photos (either reason) unless asked
  selected: new Set(), // proposal-card selection keys "asset:appearance"
  expanded: null, // card key currently showing the full-photo overlay
  final: null, // /api/final-check payload
  finalPerson: null,
  finalSelected: new Set(), // final-check item keys, default OFF
  finalNames: {}, // retargeted write-as names per item key
  jobActive: false,
  jobWindows: 0,
  jobLast: null,
  coreDown: false,
  finalLoading: false, // /api/final-check in flight — spinner, never "empty"
  anchorsOpen: false, // Final check: "Already in Immich" details collapsed by default
  proposalsAnchorsOpen: false, // Proposals: collapsible "Anchors" row, same idea
};
let evidenceToken = 0; // discards stale fetches when the selection moves on

function keyOf(row) {
  return `${row.window}:${row.cluster}`;
}
function akey(e) {
  return `${e.asset_id}:${e.appearance}`;
}
function activeRow() {
  return state.clusters.find(c => keyOf(c) === state.activeKey) || null;
}
// Fully-labeled groups and decided (confirmed/skipped) clusters are hidden
// from the queue unless the operator asks for them.
function visibleClusters() {
  return state.clusters.filter(
    c => state.showLabeled || (!c.fully_labeled && c.status === "open")
  );
}

/* ---------- API ---------- */
async function fetchJson(path) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`);
  } catch (err) {
    noteCoreDown();
    throw err;
  }
  if (!res.ok) {
    if (res.status === 502) noteCoreDown(); // UI proxies /api/* to the core
    throw new Error(`${res.status} ${res.statusText}`);
  }
  noteCoreUp();
  return res.json();
}

async function postJson(path, body) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

function noteCoreDown() {
  if (state.coreDown) return;
  state.coreDown = true;
  render();
}
function noteCoreUp() {
  if (!state.coreDown) return;
  state.coreDown = false;
  render();
}

// The core reports its own Immich base_url, which is often a localhost
// address (correct for the core, useless in a browser on another machine).
// Rewrite localhost to the host the browser actually used to reach this UI,
// so "open in Immich" links work when the page is opened via the LAN name.
// A real hostname (e.g. an explicit [ui] immich_url override) is kept as-is.
function resolveImmichUrl(raw) {
  const url = (raw ?? "").replace(/\/$/, "");
  if (!url) return "";
  try {
    const u = new URL(url);
    if (["localhost", "127.0.0.1", "[::1]", "::1"].includes(u.hostname) && window.location.hostname) {
      u.hostname = window.location.hostname;
    }
    return u.toString().replace(/\/$/, "");
  } catch {
    return url;
  }
}

async function loadInitialState() {
  const data = await fetchJson("/api/state");
  state = {
    ...state,
    ...data,
    configKnobs: data.config_knobs ?? null,
    // A UI on another machine cannot use the core's own Immich URL (it may
    // be a localhost address); the UI server can inject a reachable one.
    immichUrl: resolveImmichUrl(window.__REID_UI__?.immichUrl ?? data.immich_url),
    uiCommit: window.__REID_UI__?.commit ?? null,
    coreCommit: data.core_commit ?? null,
  };
  state.activeKey = state.clusters.length ? keyOf(state.clusters[0]) : null;
  state.activeDay = state.clusters.length ? state.clusters[0].window : null;
  render();
}

async function loadEvidence(cluster, window) {
  const token = ++evidenceToken;
  try {
    const data = await fetchJson(`/api/evidence?cluster=${cluster}&window=${encodeURIComponent(window)}`);
    if (token !== evidenceToken) return;
    state.evidence = data;
    state.evidenceLoading = false;
    renderEvidence();
    const row = activeRow();
    if (row) {
      state.assignment = buildAssignment(row);
      renderPane();
    }
  } catch (err) {
    if (token !== evidenceToken) return;
    state.evidenceLoading = false;
    toast(`failed to load evidence: ${err.message}`);
  }
}

async function loadPeople() {
  const data = await fetchJson("/api/people");
  state.people = data.people || [];
}

async function loadFinal() {
  state.finalLoading = true;
  render();
  try {
    state.final = await fetchJson("/api/final-check");
    if (!state.final.persons.some(p => p.name === state.finalPerson)) {
      state.finalPerson = state.final.persons[0]?.name ?? null;
    }
    // Written items and items retargeted away from their person drop out.
    const live = new Set(state.final.persons.flatMap(p => p.items.map(akey)));
    for (const key of [...state.finalSelected]) if (!live.has(key)) state.finalSelected.delete(key);
    for (const key of Object.keys(state.finalNames)) if (!live.has(key)) delete state.finalNames[key];
  } catch (err) {
    state.final = { persons: [], error: err.message };
  }
  state.finalLoading = false;
  render();
}

/* ---------- small helpers ---------- */
function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[m]));
}
function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.getElementById("toasthost").replaceChildren(t);
  setTimeout(() => t.remove(), 3200);
}
function assetLabel(assetId) {
  const card = state.evidence.find(e => e.asset_id === assetId)
    || state.final?.persons.flatMap(p => p.items).find(e => e.asset_id === assetId);
  return (card && card.asset_name) || `${assetId.slice(0, 8)}…`;
}
function statusChip(status) {
  const map = {
    will_write: ["ok", "will write"],
    already_labeled: ["acc", "already labeled"],
    conflict_skip: ["bad", "labels disagree"],
    no_head_skip: ["warn", "no face found"],
    ask_for_name: ["", "needs a name"],
    rejected: ["bad", "not this person"],
  };
  return map[status] || ["", status];
}
function cropImg(e, w, h, withContext) {
  if (!e.asset_id) return "";
  const extra = withContext ? "&expand=0.6&outline=1&neighbours=1" : "";
  return `<img class="crop" loading="lazy" width="${w}" height="${h}"
    src="/api/crop?asset_id=${encodeURIComponent(e.asset_id)}&appearance=${e.appearance}${extra}"
    alt="person crop">`;
}
function renderCrops(crops, w, h) {
  return crops.map(c => cropImg(c, w, h)).join("");
}
function pausedByRun() {
  if (!state.jobActive) return false;
  toast("A photo scan is running — writing is paused until it finishes.");
  return true;
}

/* ---------- top bar / banner ---------- */
function bannerHTML() {
  if (state.coreDown) {
    return `<div class="banner down">Can't reach the server — is it running? Retrying…</div>`;
  }
  if (state.jobActive) {
    const n = state.jobWindows;
    return `<div class="banner run"><span id="jobProgressText">Scanning photos — ${n} ${n === 1 ? "day" : "days"} done</span> · writing is paused <button id="cancelRun">Cancel scan</button></div>`;
  }
  return "";
}

function lastRunChipHTML() {
  const run = state.jobLast;
  if (state.jobActive || !run || run.state === "done") return "";
  const label =
    run.state === "cancelled" ? "last scan cancelled" :
    run.state === "interrupted" ? "last scan interrupted" : "last scan failed";
  return `<span class="chip bad" title="${esc(run.error || label)}">${label}</span>`;
}

function tabsHTML() {
  return `
    <div class="tabs">
      <button class="tab ${state.view === "proposals" ? "sel" : ""}" data-view="proposals">Proposals</button>
      <button class="tab ${state.view === "final" ? "sel" : ""}" data-view="final">Final check</button>
    </div>`;
}

function topbarHTML() {
  const isP = state.view === "proposals";
  return `
  <div class="top">
    ${tabsHTML()}
    ${isP ? `<span class="chip acc">${visibleClusters().filter(c => c.status === "open").length} open</span>` : `<span class="chip acc">${(state.final?.persons ?? []).reduce((n, p) => n + p.items.filter(i => !i.written).length, 0)} to review</span>`}
    ${lastRunChipHTML()}
    <span class="spacer"></span>
    <span class="ver mono muted" title="running version — ui ${esc(state.uiCommit ?? "?")} · core ${esc(state.coreCommit ?? "?")}">ui ${esc(state.uiCommit ?? "?")} · core ${esc(state.coreCommit ?? "?")}</span>
    ${isP ? `
      <button id="gearBtn" title="Settings">⚙</button>` : ""}
    <label title="Photos already labeled in Immich need no action — show them here too">
      <input type="checkbox" id="showLabeledToggle" ${state.showLabeled ? "checked" : ""}> show already labeled</label>
    <button id="runNow" ${state.jobActive ? "disabled" : ""} title="Look for new photos and regroup everything now">${state.jobActive ? "Scanning…" : "Run now"}</button>
    <div class="cfgpop" id="cfgPop">${configPopoverHTML()}</div>
  </div>`;
}

function configPopoverHTML() {
  const k = state.configKnobs;
  if (!k) return `<div class="muted">settings unavailable</div>`;
  const rows = [
    ["windowDays", "Days grouped together", k.window_days, 1, 30, 1],
    ["distanceThreshold", "How alike faces must be to group", k.distance_threshold, 0.2, 1, 0.01],
    ["confidenceFloor", "Minimum detection confidence", k.confidence_floor, 0, 1, 0.01],
    ["minBoxHeight", "Minimum person size (pixels)", k.min_box_height, 40, 300, 10],
    ["faceOverlap", "How much a face must sit inside its person", k.face_overlap, 0.1, 1, 0.05],
  ];
  return rows.map(([key, label, value, min, max, step]) =>
    `<label>${label} <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-cfg="${key}"> <span class="mono" data-cfg-val="${key}">${value}</span></label>`
  ).join("")
    // Local view preference (not a server knob): ignored photos are hidden
    // from the grid unless asked for.
    + `<label class="cfgpref"><input type="checkbox" id="showIgnoredToggle" ${state.showIgnored ? "checked" : ""}> Show ignored photos</label>`
    + `<button class="primary" id="cfgSave" style="width:100%;margin-top:8px">Save settings</button>`
    + `<div class="muted">Changes apply on the next run.</div>`;
}

/* ---------- render shell ---------- */
// Crop images render at opacity:0 until this marks them loaded (CSS fade-in).
// Must run for every render path — Proposals grid AND Final check cards.
function wireCropFadeIn(root) {
  root.querySelectorAll("img.crop, img.fullphoto").forEach(img => {
    const done = () => img.classList.add("loaded");
    if (img.complete) done();
    else {
      img.addEventListener("load", done, { once: true });
      img.addEventListener("error", done, { once: true });
    }
  });
}

function render() {
  const root = document.getElementById("app");
  root.classList.toggle("final", state.view === "final");
  root.innerHTML = `
    ${bannerHTML()}
    ${topbarHTML()}
    ${state.view === "proposals" ? proposalsHTML() : finalHTML()}
  `;
  wireCropFadeIn(root);
  wireTopEvents();
  if (state.view === "proposals") {
    wireProposalEvents();
    renderEvidence();
    renderPane();
  } else {
    wireFinalEvents();
  }
}

function wireTopEvents() {
  document.querySelectorAll(".tab[data-view]").forEach(el =>
    el.addEventListener("click", () => setView(el.dataset.view))
  );
  document.getElementById("gearBtn")?.addEventListener("click", () =>
    document.getElementById("cfgPop")?.classList.toggle("open")
  );
  document.querySelectorAll("#cfgPop input[data-cfg]").forEach(inp => {
    inp.addEventListener("input", () => {
      const key = inp.dataset.cfg;
      const val = document.querySelector(`[data-cfg-val="${key}"]`);
      if (val) val.textContent = inp.value;
    });
  });
  document.getElementById("cfgSave")?.addEventListener("click", saveConfig);
  document.getElementById("showIgnoredToggle")?.addEventListener("change", e => {
    state.showIgnored = e.target.checked;
    try { localStorage.setItem("reid-show-ignored", state.showIgnored ? "1" : "0"); } catch { /* private mode */ }
    render();
  });
  document.getElementById("showLabeledToggle")?.addEventListener("change", e => {
    state.showLabeled = e.target.checked;
    try { localStorage.setItem("reid-show-labeled", state.showLabeled ? "1" : "0"); } catch { /* private mode */ }
    if (!state.showLabeled) {
      const active = activeRow();
      if (active && (active.fully_labeled || active.status !== "open")) {
        const first = visibleClusters()[0];
        if (first) {
          state.activeKey = keyOf(first);
          state.activeDay = first.window;
          state.evidence = [];
          state.evidenceLoading = true;
          loadEvidence(first.cluster, first.window);
          state.assignment = buildAssignment(first);
        }
      }
    }
    render();
  });
  document.getElementById("runNow")?.addEventListener("click", runNow);
  document.getElementById("cancelRun")?.addEventListener("click", cancelRun);
}

function setView(view) {
  state.view = view;
  try { localStorage.setItem("reid-view", view); } catch { /* private mode */ }
  if (view === "final") loadFinal();
  else render();
}

/* ---------- Proposals tab ---------- */
function proposalsHTML() {
  return `
    <div class="days">${daysHTML()}</div>
    <div class="clusters">${clustersHTML()}</div>
    <div class="main">${mainHTML()}</div>
    <div class="pane">${paneHTML()}</div>`;
}

function daysHTML() {
  const groups = new Map();
  for (const c of visibleClusters()) {
    if (!groups.has(c.window)) groups.set(c.window, []);
    groups.get(c.window).push(c);
  }
  const days = [...groups.keys()].sort((a, b) => b.localeCompare(a));
  if (state.activeDay === null && days.length) state.activeDay = days[0];
  const rows = days.map(day => {
    const clusterRows = groups.get(day);
    const openCount = clusterRows.filter(r => r.status === "open").length;
    return `
      <div class="dayrow ${day === state.activeDay ? "sel" : ""}" data-day="${day}">
        <div class="dayname">${day}</div>
        <span class="chip ${openCount ? "acc" : ""}">${openCount}/${clusterRows.length}</span>
      </div>`;
  });
  return rows.join("") || `<div class="empty muted">no groups yet — run a scan</div>`;
}

function clustersHTML() {
  const rows = visibleClusters().filter(c => c.window === state.activeDay);
  if (!rows.length) return `<div class="empty muted">select a day</div>`;
  return rows.map(c => `
    <div class="item ${keyOf(c) === state.activeKey ? "sel" : ""} ${c.status !== "open" ? "done" : ""}" data-key="${keyOf(c)}">
      <div class="item-row">
        <div class="strip">${renderCrops(c.crops || [], 26, 36)}</div>
        <div class="item-info">
          <div class="item-name">${c.proposed_name ? esc(c.proposed_name) : '<span class="muted">unnamed</span>'}</div>
          <div class="item-meta mono">group ${c.cluster} · ${(c.confidence * 100).toFixed(0)}% match · ${c.appearances} photos · ${c.status === "confirmed" ? "confirmed" : c.status === "skipped" ? "skipped" : ""}</div>
        </div>
      </div>
    </div>`).join("");
}

function mainHTML() {
  const c = activeRow();
  if (!c) {
    return `<div class="main-header"><span class="cluster-id mono">—</span><h2 class="muted">Select a group</h2></div><div class="evgrid"></div>`;
  }
  return `
    <div class="main-header">
      <span class="cluster-id mono">${c.window} / ${c.cluster}</span>
      <h2>${c.proposed_name ? esc(c.proposed_name) : '<span class="muted">unnamed group</span>'}</h2>
    </div>
    <div class="muted cluster-anchor">${c.anchor || "no Immich label found"} · ${(c.confidence * 100).toFixed(0)}% match</div>
    <div class="evgrid" id="evgrid"></div>`;
}

/* The evidence card: clickable photo, full-photo overlay with all sibling
 * outlines, Immich / ReID / You rows, selection checkbox, per-card actions. */
function cardHTML(e) {
  const [chipClass, chipText] = statusChip(e.status);
  const sel = state.selected.has(akey(e));
  const link = state.immichUrl ? `${state.immichUrl}/photos/${encodeURIComponent(e.asset_id)}` : null;
  const youRow = e.pin ? `you set: ${esc(e.pin)}`
    : e.ignored ? "ignored — never labeled"
    : e.rejected_name ? `excluded — not “${esc(e.rejected_name)}”`
    : e.dismissed ? "you skipped this group"
    : null;
  const rejectable = e.proposed_name && e.status !== "rejected" && !e.ignored && e.status !== "already_labeled";
  const wrongLabelable = e.status === "already_labeled" && e.immich_label && !e.ignored;
  return `
  <div class="evcard ${sel ? "selected" : ""} ${e.ignored ? "evignored" : ""}" data-asset="${e.asset_id}" data-appearance="${e.appearance}">
    ${state.expanded === akey(e) ? fullPhotoHTML(e) : `
    <div class="cropwrap">
      ${link ? `<a href="${link}" target="_blank" rel="noopener" title="open in Immich">${cropImg(e, 150, 170, true)}</a>` : cropImg(e, 150, 170, true)}
      <button class="photobtn" data-expand="${akey(e)}" title="show the whole photo with everyone in it boxed">full photo</button>
    </div>`}
    <label class="selrow" title="tick to apply an action to several photos at once">
      <input type="checkbox" data-sel="${akey(e)}" ${sel ? "checked" : ""}> select</label>
    <div class="inforow"><b>Immich:</b><span>${e.immich_label ? esc(e.immich_label) : '<span class="muted">—</span>'}</span></div>
    <div class="inforow"><b>ReID:</b><span>${e.proposed_name ? esc(e.proposed_name) : '<span class="muted">needs a name</span>'} <span class="chip ${chipClass}">${esc(chipText)}</span></span></div>
    <div class="inforow"><b>You:</b><span>${youRow ? youRow : '<span class="muted">—</span>'}</span></div>
    <div class="date-conf">${esc(e.date)} · ${(e.confidence * 100).toFixed(0)}%</div>
    ${link ? `<div class="url mono"><a href="${link}" target="_blank" rel="noopener">${esc(link)}</a></div>` : ""}
    <div class="chips">
      ${e.sibling_count ? `<span class="chip" title="more people in this photo — expand to see them boxed">${e.sibling_count} other${e.sibling_count === 1 ? "" : "s"} in photo</span>` : ""}
      ${e.conflict_names?.length >= 2 ? `<span class="chip warn">labels disagree: ${esc(e.conflict_names.join(" / "))}</span>` : ""}
    </div>
    <div class="cardbtns">
      ${e.ignored
        ? `<button data-unignore="${akey(e)}">Undo ignore</button>`
        : `<button data-ignore="${akey(e)}" data-reason="not_a_person" title="Not a person — it won't be suggested again and is never labeled">Not a person</button><button data-ignore="${akey(e)}" data-reason="ignore" title="Ignore this person — won't be suggested again, never labeled">Ignore this person</button>`}
      ${e.pin
        ? `<button data-unpin="${akey(e)}">Undo person</button><button data-assign="${akey(e)}">Change person…</button>`
        : `<button data-assign="${akey(e)}" title="Set the person for this photo — applies from the next scan">Pin as… for next run</button>`}
      ${rejectable ? `<button data-reject="${akey(e)}" data-name="${esc(e.proposed_name)}">Not this person</button>` : ""}
      ${e.status === "rejected" ? `<button data-unreject="${akey(e)}" data-name="${esc(e.rejected_name ?? "")}">Undo exclusion</button>` : ""}
      ${wrongLabelable ? `<button data-wronglabel="${akey(e)}" data-name="${esc(e.immich_label)}">Wrong label</button>` : ""}
    </div>
    ${e.conflict_names?.length >= 2 && !e.ignored ? `
    <div class="resolve-row">
      <span class="muted">which one is it?</span>
      ${e.conflict_names.map(name => `<button class="b-resolve ${e.pin === name ? "resolved" : ""}" data-resolve="${akey(e)}" data-name="${esc(name)}">${esc(name)}</button>`).join("")}
    </div>` : ""}
  </div>`;
}

/* Full photo with every stored appearance outlined; the card's own appearance
 * highlighted. Boxes are pixel-space; the SVG viewBox follows the loaded
 * image's natural size, so they map 1:1. */
function fullPhotoHTML(e) {
  const rects = (e.siblings || []).map(s => {
    const self = s.appearance === e.appearance;
    return `<rect class="pbox ${self ? "self" : ""}" x="${s.box[0]}" y="${s.box[1]}"
      width="${s.box[2] - s.box[0]}" height="${s.box[3] - s.box[1]}"/>
      ${self ? `<text class="ptag" x="${s.box[0]}" y="${Math.max(s.box[1] - 4, 10)}">this one</text>` : ""}`;
  }).join("");
  return `
  <div class="fullwrap">
    <img class="fullphoto" src="/api/crop?full=1&asset_id=${encodeURIComponent(e.asset_id)}" alt="full photo"
      onload="fitOverlay(this)">
    <svg class="overlay" onload="fitOverlay(this.previousElementSibling)">${rects}</svg>
    <button class="photobtn" data-expand="${akey(e)}">crop</button>
  </div>`;
}
function fitOverlay(img) {
  const svg = img?.parentElement?.querySelector("svg.overlay");
  if (svg && img.naturalWidth) svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
}

function renderEvidence() {
  const grid = document.getElementById("evgrid");
  if (!grid) return;
  if (state.evidenceLoading) {
    grid.innerHTML = `<div class="evloading">loading photos…</div>`;
    return;
  }
  // Anchors (already labeled in Immich) get their own collapsible row, like
  // Final check: they never need action, but the count tells you the group
  // is anchored and expanding shows the Immich labels. Ignored photos
  // (either reason) need no action either: hidden unless asked for in ⚙
  // settings ("Show ignored photos").
  const actionable = state.evidence.filter(
    e => e.status !== "already_labeled" && (state.showIgnored || !e.ignored)
  );
  const anchors = state.evidence.filter(e => e.status === "already_labeled");
  const anchorName = state.assignment?.anchor ?? activeRow()?.anchor ?? null;
  grid.innerHTML = `${actionable.map(cardHTML).join("")}
    ${anchors.length ? `
    <details class="anchors" ${state.proposalsAnchorsOpen ? "open" : ""}>
      <summary>Anchors — already labeled in Immich (${anchors.length})${anchorName ? ` · “${esc(anchorName)}”` : ""}</summary>
      <div class="evgrid">${anchors.map(cardHTML).join("")}</div>
    </details>` : ""}
    ${!actionable.length && state.evidence.length ? `<div class="empty muted">${
      anchors.length && !state.evidence.some(e => e.ignored)
        ? "every photo in this group is already labeled — nothing to decide here"
        : "nothing to decide here — everything is ignored or already labeled (tick “Show ignored photos” in ⚙ settings to view ignored ones)"
    }</div>` : ""}`;
  // Crop fade-in, same as before.
  wireCropFadeIn(grid);
  wireCardEvents();
  // Remember the anchors open/closed state across re-renders (details
  // handles its own toggling; no re-render needed here).
  const details = grid.querySelector("details.anchors");
  if (details) {
    state.proposalsAnchorsOpen = details.open;
    details.addEventListener("toggle", () => { state.proposalsAnchorsOpen = details.open; });
  }
}

function paneHTML() {
  const a = state.assignment;
  if (!a) return `<div class="name-display">—</div><div class="cluster-meta muted">Select a group</div>`;
  const hasName = a.proposed_name != null;
  const selCount = state.selected.size;
  return `
    <div class="name-display">${hasName ? esc(a.proposed_name) : '<span class="muted">—</span>'}</div>
    <div class="cluster-meta muted">${a.total_appearances} photos in this group · ${a.writable} to write · ${a.conflicted} label conflicts · ${a.labeled} already labeled</div>
    ${!hasName ? `<button class="b-name primary" style="width:100%;margin-bottom:10px">Name this group</button>` : ""}
    <div class="name-prompt">
      <label class="muted">Assign to</label>
      <input type="text" id="nameInput" list="peopleList" value="${hasName ? esc(a.proposed_name) : ""}" ${hasName ? "" : 'placeholder="Type or pick an existing person…"'} ${state.activeKey === null ? "disabled" : ""}>
      <datalist id="peopleList">${state.people.map(p => `<option value="${esc(p)}">`).join("")}</datalist>
      <div class="hint">an existing person attaches to them · a new name creates the person when you write. Naming sets who this group is suggested as from the next scan.</div>
    </div>
    <div class="actions">
      ${state.activeKey !== null ? `
        <button class="b-ok primary" ${state.jobActive ? "disabled" : ""}>Confirm proposal</button>
        <button class="b-skip">Skip group</button>` : `<div class="chip">Select a group</div>`}
    </div>
    ${a.cluster_status !== "open" && state.activeKey !== null ? `
      <button class="b-reopen" data-key="${a.window}:${a.cluster}" style="width:100%;margin-top:8px">Reopen group</button>` : ""}
    <hr>
    <div class="bulkbar">
      <b>${selCount} selected</b>
      <div class="bulkrow">
        <button data-bulk="selall" ${(!state.evidence.length || state.selected.size === state.evidence.length || state.jobActive) ? "disabled" : ""}>Select all</button>
        <button data-bulk="selnone" ${(!state.selected.size || state.jobActive) ? "disabled" : ""}>Deselect all</button>
      </div>
      <div class="bulkrow">
        <button data-bulk="ignore" ${!selCount || state.jobActive ? "disabled" : ""}>Ignore selected</button>
        <button data-bulk="unignore" ${!selCount || state.jobActive ? "disabled" : ""}>Undo ignore</button>
        <button data-bulk="reject" ${!selCount || state.jobActive ? "disabled" : ""}>Not this person</button>
      </div>
      <div class="bulkrow">
        <button data-bulk="pin" ${!selCount || state.jobActive ? "disabled" : ""}>Pin selected as… for next run</button>
      </div>
      <div class="hint">Actions apply to the photos shown here only. “Pin as X” applies from the next scan; in Final check, “Write as X” labels in Immich right away.</div>
    </div>
    <hr>
    <div class="footer muted">⚙ Settings (top right) change how photos are grouped — applied from the next scan.</div>`;
}

function renderPane() {
  const pane = document.querySelector(".pane");
  if (pane) {
    pane.innerHTML = paneHTML();
    wirePaneEvents();
  }
}

function buildAssignment(clusterRow) {
  const w = state.evidence.filter(e => e.cluster === clusterRow.cluster && e.window === clusterRow.window);
  if (!w.length && clusterRow.appearances != null) {
    return {
      cluster: clusterRow.cluster, window: clusterRow.window, cluster_status: clusterRow.status,
      proposed_name: clusterRow.proposed_name, anchor: clusterRow.anchor,
      total_appearances: clusterRow.appearances, writable: clusterRow.writable,
      conflicted: clusterRow.conflicted, labeled: clusterRow.labeled,
    };
  }
  return {
    cluster: clusterRow.cluster, window: clusterRow.window, cluster_status: clusterRow.status,
    proposed_name: clusterRow.proposed_name, anchor: clusterRow.anchor,
    total_appearances: w.length,
    writable: w.filter(e => e.status === "will_write").length,
    conflicted: w.filter(e => e.status === "conflict_skip").length,
    labeled: w.filter(e => e.status === "already_labeled").length,
  };
}

/* ---------- Proposals events ---------- */
function wireProposalEvents() {
  document.querySelectorAll(".days .dayrow").forEach(el =>
    el.addEventListener("click", () => selectDay(el.dataset.day))
  );
  document.querySelectorAll(".clusters .item[data-key]").forEach(el =>
    el.addEventListener("click", () => selectCluster(el.dataset.key))
  );
}

function selectDay(day) {
  state.activeDay = day;
  const rows = visibleClusters().filter(c => c.window === day);
  const first = rows.find(c => c.status === "open") || rows[0];
  if (first) selectCluster(keyOf(first));
  else render();
}

function selectCluster(key) {
  state.activeKey = key;
  const row = activeRow();
  if (row) {
    state.activeDay = row.window;
    state.evidence = [];
    state.evidenceLoading = true;
    loadEvidence(row.cluster, row.window);
    state.assignment = buildAssignment(row);
  }
  render();
}

function wireCardEvents() {
  document.querySelectorAll("[data-sel]").forEach(el =>
    el.addEventListener("change", () => {
      const k = el.dataset.sel;
      if (el.checked) state.selected.add(k);
      else state.selected.delete(k);
      renderEvidence();
      renderPane();
    })
  );
  document.querySelectorAll("[data-expand]").forEach(el =>
    el.addEventListener("click", () => {
      const k = el.dataset.expand;
      state.expanded = state.expanded === k ? null : k;
      renderEvidence();
    })
  );
  document.querySelectorAll("[data-ignore]").forEach(el =>
    el.addEventListener("click", () => ignoreAppearance(el.dataset.ignore, el.dataset.reason)));
  document.querySelectorAll("[data-unignore]").forEach(el =>
    el.addEventListener("click", () => unignoreAppearance(el.dataset.unignore)));
  document.querySelectorAll("[data-assign]").forEach(el =>
    el.addEventListener("click", () => assignPrompt(el.dataset.assign)));
  document.querySelectorAll("[data-unpin]").forEach(el =>
    el.addEventListener("click", () => unpinAppearance(el.dataset.unpin)));
  document.querySelectorAll("[data-reject]").forEach(el =>
    el.addEventListener("click", () => rejectAppearance(el.dataset.reject, el.dataset.name)));
  document.querySelectorAll("[data-unreject]").forEach(el =>
    el.addEventListener("click", () => unrejectAppearance(el.dataset.unreject, el.dataset.name)));
  document.querySelectorAll("[data-wronglabel]").forEach(el =>
    el.addEventListener("click", () => markWrongLabel(el.dataset.wronglabel, el.dataset.name)));
  document.querySelectorAll("[data-resolve]").forEach(el =>
    el.addEventListener("click", () => pinAppearance(el.dataset.resolve, el.dataset.name)));
}

function wirePaneEvents() {
  const nameInput = document.getElementById("nameInput");
  if (nameInput) {
    nameInput.addEventListener("change", () => {
      const v = nameInput.value.trim();
      if (v && state.assignment) {
        state.assignment.proposed_name = v;
        const row = activeRow();
        if (row) row.proposed_name = v;
        toast(`Group named “${v}” (${state.people.includes(v) ? "existing person" : "new person"}).`);
        render();
      }
    });
  }
  document.querySelector(".b-ok")?.addEventListener("click", confirmCluster);
  document.querySelector(".b-skip")?.addEventListener("click", () => {
    const c = activeRow();
    if (c) dismissCluster(c.cluster, c.window, true);
  });
  document.querySelector(".b-name")?.addEventListener("click", () => namePrompt());
  document.querySelector(".b-reopen")?.addEventListener("click", e => {
    const [window, cluster] = e.target.dataset.key.split(":");
    dismissCluster(Number(cluster), window, false);
    confirmClusterState(Number(cluster), window, false);
  });
  document.querySelectorAll("[data-bulk]").forEach(btn =>
    btn.addEventListener("click", () => bulkAction(btn.dataset.bulk)));
}

async function bulkAction(action) {
  if (action === "selall") {
    state.evidence.forEach(e => state.selected.add(akey(e)));
    renderEvidence();
    renderPane();
    return;
  }
  if (action === "selnone") {
    state.selected.clear();
    renderEvidence();
    renderPane();
    return;
  }
  if (pausedByRun() || !state.selected.size) return;
  const items = [...state.selected].map(k => {
    const [asset_id, appearance] = k.split(":");
    return { asset_id, appearance: parseInt(appearance, 10) };
  });
  let name = null;
  let reason = "ignore";
  if (action === "pin") {
    name = await nameModal("Pin selected as which person?", "Applies from the next scan.");
    if (!name) return;
  }
  if (action === "reject") {
    const row = activeRow();
    name = row?.proposed_name;
    if (!name) { toast("name the group first — then 'not this person' means something"); return; }
  }
  if (action === "ignore") {
    reason = await nameModal(
      "Ignore as what?",
      "Not a person → treated as a false detection · Ignore this person → skipped but kept as a person."
    );
    if (!reason) return;
    if (reason.toLowerCase().includes("not a person")) reason = "not_a_person";
    else reason = "ignore";
  }
  const path = { ignore: "/api/bulk-ignore", unignore: "/api/bulk-unignore", pin: "/api/bulk-pin", reject: "/api/bulk-reject" }[action];
  try {
    const data = await postJson(path, { items, ...(name ? { name } : {}), ...(action === "ignore" ? { reason } : {}) });
    if (data.error) { toast(`bulk ${action} failed: ${data.error}`); return; }
    toast(`bulk ${action}: ${data.count} photo(s) — ${action === "pin" ? `saved as “${name}” from the next scan` : action === "reject" ? `marked not “${name}”` : action === "ignore" ? `ignored as ${reason === "not_a_person" ? "not a person" : "ignore"}` : action}`);
    state.selected.clear();
    await loadInitialState();
    const row = activeRow();
    if (row) { state.evidence = []; state.evidenceLoading = true; loadEvidence(row.cluster, row.window); state.assignment = buildAssignment(row); }
    render();
  } catch (err) {
    toast(`bulk ${action} failed: ${err.message}`);
  }
}

/* ---------- Final check tab ---------- */
function finalHTML() {
  const persons = state.final?.persons ?? [];
  const person = persons.find(p => p.name === state.finalPerson) || persons[0];
  return `
    <div class="persons">${personsHTML(persons)}</div>
    <div class="finalmain">${finalMainHTML(person)}</div>`;
}

// While /api/final-check is in flight, show a spinner in both panes — never
// the empty-state text, which reads as "nothing to do" while the proposals
// are still loading.
const FINAL_LOADING_HTML = `
  <div class="evloading final-loading">Loading proposals for Final check…</div>`;

function personsHTML(persons) {
  if (state.finalLoading) return FINAL_LOADING_HTML;
  // Persons whose photos are all already in Immich need no action: hidden
  // unless "show already labeled" is on.
  const visible = persons.filter(p => state.showLabeled || p.items.some(i => !i.written));
  if (!visible.length) {
    return persons.length
      ? `<div class="empty muted">nothing to review — all already labeled. Tick “show already labeled” to view them.</div>`
      : `<div class="empty muted">nothing to check yet — confirm groups in the Proposals tab or run a scan</div>`;
  }
  return visible.map(p => {
    const actionable = p.items.filter(i => !i.written).length;
    const anchorsOnly = actionable === 0;
    return `
    <div class="personrow ${p.name === state.finalPerson ? "sel" : ""}" data-person="${esc(p.name)}">
      <b>${esc(p.name)}</b>
      <span class="chip ${anchorsOnly ? "" : "acc"}">${actionable}${anchorsOnly ? " · anchors only" : ""}</span>
    </div>`;
  }).join("");
}

function finalMainHTML(person) {
  if (state.finalLoading) return FINAL_LOADING_HTML;
  if (state.final?.error) return `<div class="panerr">final check failed to load: ${esc(state.final.error)}</div>`;
  if (!person) return `<div class="empty muted">select a person</div>`;
  const actionable = person.items.filter(i => !i.written);
  const anchors = person.items.filter(i => i.written);
  return `
    ${writebarHTML(person, actionable)}
    <div class="main" style="grid-row:auto;height:auto;overflow:visible;padding:12px">
      <h2 style="margin:4px 0">${esc(person.name)}</h2>
      <div class="hint" style="margin-bottom:10px">Photos to label for ${esc(person.name)} — suggestions, your pins, conflicts. Tick the ones to label; nothing is written until you press Write. Ticks are off by default.</div>
      ${state.showLabeled && anchors.length ? `
      <details class="anchors" ${state.anchorsOpen ? "open" : ""}>
        <summary>Already in Immich (${anchors.length}) — no action needed</summary>
        <div class="evgrid">${anchors.map(finalCardHTML).join("")}</div>
      </details>` : ""}
      ${actionable.length
        ? `<div class="evgrid" id="actionableGrid">${actionable.map(finalCardHTML).join("")}</div>`
        : `<div class="empty muted">${anchors.length ? "everything here is already labeled in Immich" : "no photos for this person yet"}</div>`}
    </div>`;
}

// The write bar is re-rendered in isolation on every checkbox tick so the
// grid (and the user's scroll/focus position) never gets rebuilt.
function writebarHTML(person, actionable) {
  const selected = actionable.filter(i => state.finalSelected.has(akey(i)));
  const totalSelected = (state.final?.persons ?? []).reduce(
    (n, p) => n + p.items.filter(i => !i.written && state.finalSelected.has(akey(i))).length, 0);
  return `
    <div class="writebar">
      <button id="writePerson" class="primary" ${selected.length && !state.jobActive ? "" : "disabled"}>
        Write ${selected.length} selected as “${esc(person.name)}” to Immich</button>
      <button id="selAll">Select all</button>
      <button id="selNone">Deselect all</button>
      <button id="retargetSel" ${selected.length && !state.jobActive ? "" : "disabled"} title="label the selected photos as another person — this write targets that person right away">Write selected as…</button>
      <span class="spacer"></span>
      <button id="writeAll" class="primary" ${totalSelected && !state.jobActive ? "" : "disabled"}>
        Write all ticked across all people (${totalSelected})</button>
    </div>`;
}

// Replace the write bar and re-wire its buttons (checkbox ticks stay put).
function refreshWritebar() {
  const bar = document.querySelector(".writebar");
  const person = (state.final?.persons ?? []).find(p => p.name === state.finalPerson) ?? (state.final?.persons ?? [])[0];
  if (!bar || !person) return;
  bar.outerHTML = writebarHTML(person, person.items.filter(i => !i.written));
  wireWritebar();
}

function finalCardHTML(i) {
  const key = akey(i);
  const on = state.finalSelected.has(key);
  const link = state.immichUrl ? `${state.immichUrl}/photos/${encodeURIComponent(i.asset_id)}` : null;
  const [cc, ct] = { proposal: ["acc", "ReID suggestion"], pin: ["acc", "you set this"], conflict: ["bad", "labels disagree"], written: ["ok", "in Immich"] }[i.source] || ["", i.source];
  const writeAs = state.finalNames[key] ?? i.name;
  return `
  <div class="evcard ${on ? "selected" : ""}" data-key="${key}">
    ${state.expanded === key ? fullPhotoHTML(i) : `
    <div class="cropwrap">
      ${link ? `<a href="${link}" target="_blank" rel="noopener" title="open in Immich">${cropImg(i, 150, 170, true)}</a>` : cropImg(i, 150, 170, true)}
      <button class="photobtn" data-expand="${key}" title="show the whole photo with everyone in it boxed">full photo</button>
    </div>`}
    <label class="selrow" title="tick to label this photo in Immich when you write (off by default)">
      <input type="checkbox" data-fsel="${key}" ${on ? "checked" : ""}${i.written ? " disabled title=\"already in Immich\"" : ""}> write to Immich</label>
    <div class="inforow"><b>Write as:</b><span><b>${esc(writeAs)}</b>${state.finalNames[key] ? ' <span class="chip warn">changed</span>' : ""}</span></div>
    <div class="inforow"><b>Source:</b><span><span class="chip ${cc}">${ct}</span>${i.written ? ' <span class="chip ok">written</span>' : ""}</span></div>
    <div class="chips">
      ${i.sibling_count ? `<span class="chip" title="more people in this photo — expand to see them boxed">${i.sibling_count} other${i.sibling_count === 1 ? "" : "s"} in photo</span>` : ""}
    </div>
    <div class="date-conf mono muted">${esc(i.asset_name || i.asset_id)} · ${esc(i.window)} · group ${i.cluster}</div>
    <div class="cardbtns">
      <button data-fassign="${key}">Write as…</button>
    </div>
  </div>`;
}

function wireFinalEvents() {
  document.querySelectorAll(".personrow[data-person]").forEach(el =>
    el.addEventListener("click", () => { state.finalPerson = el.dataset.person; render(); }));
  document.querySelectorAll("[data-expand]").forEach(el =>
    el.addEventListener("click", () => {
      const k = el.dataset.expand;
      state.expanded = state.expanded === k ? null : k;
      render();
    })
  );
  // Anchors section: remember open/closed across re-renders (details handles
  // its own toggling; no render needed here).
  const anchors = document.querySelector("details.anchors");
  if (anchors) {
    state.anchorsOpen = anchors.open;
    anchors.addEventListener("toggle", () => { state.anchorsOpen = anchors.open; });
  }
  // Checkbox ticks must NOT rebuild the page: update the card class and the
  // write bar only, so the user's scroll/focus position stays put.
  document.querySelectorAll("[data-fsel]").forEach(el =>
    el.addEventListener("change", () => {
      const k = el.dataset.fsel;
      if (el.checked) state.finalSelected.add(k);
      else state.finalSelected.delete(k);
      const card = el.closest(".evcard");
      if (card) card.classList.toggle("selected", el.checked);
      refreshWritebar();
    }));
  wireWritebar();
  document.querySelectorAll("[data-fassign]").forEach(el =>
    el.addEventListener("click", async () => {
      const name = await nameModal("Write this photo as which person?", "This photo will be labeled as that person in Immich right away (it also stays set for the next scan).");
      if (!name) return;
      const key = el.dataset.fassign;
      const data = await postJson("/api/retarget", { items: [keyItem(key)], name });
      if (data.error) { toast(`failed: ${data.error}`); return; }
      state.finalNames[key] = name;
      toast(`“${assetLabel(key.split(":")[0])}” will be labeled as “${name}” in Immich right away — not just saved for the next scan`);
      loadFinal();
    }));
}

function wireWritebar() {
  document.getElementById("selAll")?.addEventListener("click", () => {
    const person = state.final.persons.find(p => p.name === state.finalPerson);
    person?.items.forEach(i => { if (!i.written) state.finalSelected.add(akey(i)); });
    render();
  });
  document.getElementById("selNone")?.addEventListener("click", () => {
    const person = state.final.persons.find(p => p.name === state.finalPerson);
    person?.items.forEach(i => state.finalSelected.delete(akey(i)));
    render();
  });
  document.getElementById("writePerson")?.addEventListener("click", () => writeSelected(state.finalPerson));
  document.getElementById("writeAll")?.addEventListener("click", writeAllSelected);
  document.getElementById("retargetSel")?.addEventListener("click", async () => {
    const person = state.final.persons.find(p => p.name === state.finalPerson);
    const items = person?.items.filter(i => !i.written && state.finalSelected.has(akey(i))).map(i => ({ asset_id: i.asset_id, appearance: i.appearance })) ?? [];
    const name = await nameModal("Write all selected as which person?", "These photos will be labeled as that person in Immich right away (and stay set for the next scan).");
    if (!name) return;
    const data = await postJson("/api/retarget", { items, name });
    if (data.error) { toast(`failed: ${data.error}`); return; }
    for (const i of items) state.finalNames[`${i.asset_id}:${i.appearance}`] = name;
    toast(`${data.count} selected will be labeled as “${name}” in Immich right away`);
    loadFinal();
  });
}

function keyItem(key) {
  const [asset_id, appearance] = key.split(":");
  return { asset_id, appearance: parseInt(appearance, 10) };
}

// Format the per-item results of a write into a short toast suffix:
// "— 2 skipped: no head found, already labeled in Immich"
function writeResultSuffix(results, written) {
  const skipped = (results || []).filter(r => r.status && r.status !== "written");
  if (!skipped.length) return "";
  const reasons = [];
  for (const r of skipped) {
    const msg = r.message || r.status;
    if (!reasons.includes(msg)) reasons.push(msg);
  }
  const shown = reasons.slice(0, 3).join("; ") + (reasons.length > 3 ? "; …" : "");
  return ` — ${skipped.length} skipped: ${shown}`;
}

// "labeled 2 photos as “X” + tagged 1 (no face found) — 1 skipped: …"
// With no label: "labeled 2 photos in Immich across all selected people …"
function writeSummaryToast(data, label) {
  const results = data.results || [];
  const tagged = results.filter(r => r.status === "written" && r.via === "tag").length;
  const faced = (data.written || 0) - tagged;
  let msg = label
    ? `labeled ${faced} photos in Immich as “${label}”`
    : `labeled ${faced} photos in Immich across all selected people`;
  if (tagged) msg += `, tagged ${tagged} (no face found)`;
  return msg + writeResultSuffix(results, data.written);
}

async function writeSelected(personName) {
  if (pausedByRun()) return;
  const person = state.final?.persons.find(p => p.name === personName) ?? state.final?.persons[0] ?? null;
  if (!person) return;
  const writes = (person.items ?? [])
    .filter(i => state.finalSelected.has(akey(i)) && !i.written)
    .map(i => ({ asset_id: i.asset_id, appearance: i.appearance, name: state.finalNames[akey(i)] ?? personName }));
  if (!writes.length) {
    const hasSelected = person.items.some(i => state.finalSelected.has(akey(i)));
    toast(hasSelected ? "all selected are already written to Immich" : "nothing selected");
    return;
  }
  try {
    const data = await postJson("/api/write-faces", { writes });
    if (data.error) { toast(`write failed: ${data.error}`); return; }
    toast(writeSummaryToast(data, personName));
    await loadInitialState();
    await loadFinal();
  } catch (err) {
    toast(`write failed: ${err.message}`);
  }
}

async function writeAllSelected() {
  if (pausedByRun()) return;
  const writes = (state.final?.persons ?? []).flatMap(p =>
    p.items
      .filter(i => state.finalSelected.has(akey(i)) && !i.written)
      .map(i => ({ asset_id: i.asset_id, appearance: i.appearance, name: state.finalNames[akey(i)] ?? p.name }))
  );
  if (!writes.length) { toast("nothing selected"); return; }
  try {
    const data = await postJson("/api/write-faces", { writes });
    if (data.error) { toast(`write failed: ${data.error}`); return; }
    toast(writeSummaryToast(data, null));
    await loadInitialState();
    await loadFinal();
  } catch (err) {
    toast(`write failed: ${err.message}`);
  }
}

/* ---------- cluster-level actions ---------- */
async function confirmCluster() {
  if (pausedByRun()) return;
  const c = activeRow();
  if (!c) return;
  // "Confirm proposal" = confirm the current verdict on the selected photos
  // (their pin if set, else the group's proposed name) and send those to
  // Final check. With no selection, the whole group is confirmed.
  const selectedCards = state.evidence.filter(e => state.selected.has(akey(e)));
  const groupName = state.assignment?.proposed_name ?? c.proposed_name;
  let name = selectedCards.length
    ? (selectedCards.find(e => e.pin)?.pin ?? groupName)
    : groupName;
  if (!name) {
    name = await nameModal("Name this group first", "The name becomes the suggestion; the actual labeling happens in Final check.");
    if (!name) return;
  }
  const body = { window: c.window, cluster: c.cluster, name, confirmed: true };
  if (selectedCards.length) {
    body.items = selectedCards.map(e => ({ asset_id: e.asset_id, appearance: e.appearance }));
  }
  try {
    const data = await postJson("/api/confirm-cluster", body);
    if (data.error) { toast(`confirm failed: ${data.error}`); return; }
    toast(selectedCards.length
      ? `${selectedCards.length} selected photo(s) confirmed as “${name}” — in Final check now`
      : `group confirmed as “${name}” — its photos are in Final check; labeling happens there`);
    await loadInitialState();
    const first = visibleClusters()[0];
    if (first) selectCluster(keyOf(first));
    else render();
  } catch (err) {
    toast(`confirm failed: ${err.message}`);
  }
}

async function confirmClusterState(cluster, window, confirmed) {
  try {
    await postJson("/api/confirm-cluster", { window, cluster, confirmed });
  } catch { /* reopen path: best effort */ }
}

async function dismissCluster(cluster, window, dismissed) {
  try {
    const data = await postJson("/api/skip", { cluster, window, dismissed });
    if (data.error) { toast(`skip failed: ${data.error}`); return; }
    toast(dismissed ? "group skipped — it stays out of the list" : "group reopened");
    await loadInitialState();
    render();
  } catch (err) {
    toast(`skip failed: ${err.message}`);
  }
}

/* ---------- per-appearance actions (single) ---------- */
async function assignPrompt(key) {
  const name = await nameModal(
    "Pin as which person?",
    "This photo is set to that person from the next scan, and shows in Final check now."
  );
  if (!name) return;
  await pinAppearance(key, name);
}
async function ignoreAppearance(key, reason = "ignore") {
  const item = keyItem(key);
  const data = await postJson("/api/ignore", { ...item, reason });
  if (data.error) { toast(`ignore failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) card.ignored = true;
  toast(
    reason === "not_a_person"
      ? `marked “${assetLabel(item.asset_id)}” as not a person — it won't be suggested again`
      : `ignored “${assetLabel(item.asset_id)}” — won't be suggested or labeled again`
  );
  renderEvidence(); renderPane();
}
async function unignoreAppearance(key) {
  const item = keyItem(key);
  const data = await postJson("/api/unignore", item);
  if (data.error) { toast(`unignore failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) card.ignored = false;
  toast("ignore removed — back to normal from the next scan");
  renderEvidence(); renderPane();
}
async function pinAppearance(key, name) {
  const data = await postJson("/api/pin", { ...keyItem(key), name });
  if (data.error) { toast(`pin failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) card.pin = name;
  toast(`saved as “${name}” from the next scan — label it in Immich via Final check`);
  renderEvidence(); renderPane();
  if (state.view === "final") await loadFinal();
}
async function unpinAppearance(key) {
  const data = await postJson("/api/unpin", keyItem(key));
  if (data.error) { toast(`unpin failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) card.pin = null;
  toast("person setting removed — normal matching applies from the next scan");
  renderEvidence(); renderPane();
}
async function rejectAppearance(key, name) {
  if (!name) { toast("name the group first — then 'not this person' means something"); return; }
  const data = await postJson("/api/reject", { ...keyItem(key), name });
  if (data.error) { toast(`reject failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) { card.status = "rejected"; card.rejected_name = name; }
  toast(`“${assetLabel(key.split(":")[0])}” won't be suggested as “${name}” again`);
  renderEvidence(); renderPane();
}
async function unrejectAppearance(key, name) {
  if (!name) { toast("the excluded name is unknown here — undo it from the group that excluded it"); return; }
  const data = await postJson("/api/unreject", { ...keyItem(key), name });
  if (data.error) { toast(`undo failed: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) { card.status = "will_write"; card.rejected_name = null; }
  toast("exclusion removed — back to normal from the next scan");
  renderEvidence(); renderPane();
}
async function markWrongLabel(key, name) {
  const data = await postJson("/api/reject", { ...keyItem(key), name });
  if (data.error) { toast(`failed to record: ${data.error}`); return; }
  const card = state.evidence.find(e => akey(e) === key);
  if (card) card.immich_label = null;
  toast(`recorded: the “${name}” label on this photo is treated as wrong from the next scan on`);
  renderEvidence();
}

/* ---------- modal name prompt ---------- */
function nameModal(title, hint) {
  return new Promise(resolve => {
    const host = document.getElementById("modalhost");
    host.innerHTML = `<div class="modal"><div class="inner">
      <h3>${esc(title)}</h3>
      <div class="muted" style="margin-bottom:10px">${esc(hint ?? "")}</div>
      <input id="nm" list="nml" placeholder="Type or pick an existing person…" style="width:100%">
      <datalist id="nml">${state.people.map(p => `<option value="${esc(p)}">`).join("")}</datalist>
      <div class="modal-actions">
        <button id="nmc">Cancel</button><button id="nmo" class="primary">OK</button>
      </div>
    </div></div>`;
    const inp = host.querySelector("#nm");
    inp.focus();
    const done = v => { host.innerHTML = ""; resolve(v); };
    host.querySelector("#nmc").onclick = () => done(null);
    host.querySelector("#nmo").onclick = () => done(inp.value.trim() || null);
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter") { e.preventDefault(); done(inp.value.trim() || null); }
    });
  });
}
function namePrompt() {
  nameModal("Name this group", "An existing person attaches to them · a new name creates the person when you write.").then(v => {
    if (v && state.assignment) {
      state.assignment.proposed_name = v;
      const row = activeRow();
      if (row) row.proposed_name = v;
      toast(`Group named “${v}”.`);
      render();
    }
  });
}

/* ---------- pipeline runs ---------- */
async function pollJobs() {
  let data;
  try {
    data = await fetchJson("/api/jobs");
  } catch {
    return;
  }
  const wasActive = state.jobActive;
  const wasWindows = state.jobWindows;
  const prevLastState = state.jobLast?.state ?? null;
  const run = data.last_run || null;
  state.jobActive = !!data.active;
  state.jobLast = run;
  state.jobWindows = state.jobActive ? (run?.windows_done ?? 0) : 0;
  if (wasActive && !state.jobActive) {
    toast(run?.state === "done" ? "Scan finished — the list is up to date." : "Scan stopped.");
    await refreshAfterRun();
    return;
  }
  if (!wasActive && state.jobActive) { render(); return; }
  if (state.jobActive && wasWindows !== state.jobWindows) {
    const el = document.getElementById("jobProgressText");
    if (el) {
      const n = state.jobWindows;
      el.textContent = `Scanning photos — ${n} ${n === 1 ? "day" : "days"} done`;
    }
    return;
  }
  if (!state.jobActive && prevLastState !== (run?.state ?? null)) render();
}

async function refreshAfterRun() {
  try {
    await loadInitialState();
    if (state.view === "final") await loadFinal();
  } catch (err) {
    toast(`could not refresh after the run: ${err.message}`);
  }
}

async function runNow() {
  try {
    const data = await postJson("/api/jobs", { trigger: "manual" });
    if (data.error) { toast(data.error); return; }
    toast("Scan started — this can take a while.");
    await pollJobs();
  } catch (err) {
    toast(`could not start a scan: ${err.message}`);
  }
}

async function cancelRun() {
  if (!window.confirm("Stop the scan? Finished work is kept and the next scan continues from there.")) return;
  try {
    const data = await postJson("/api/jobs/cancel", {});
    if (data.error) { toast(data.error); return; }
    toast("Stopping the scan…");
    await pollJobs();
  } catch (err) {
    toast(`could not stop the run: ${err.message}`);
  }
}

/* ---------- config ---------- */
async function saveConfig() {
  const knobs = {};
  document.querySelectorAll("#cfgPop input[data-cfg]").forEach(inp => {
    const key = inp.dataset.cfg;
    knobs[key] = key === "windowDays" ? parseInt(inp.value, 10) : parseFloat(inp.value);
  });
  try {
    const data = await postJson("/api/config", knobs);
    if (data.error) toast(`tuning rejected: ${data.error}`);
    else {
      state.configKnobs = data.knobs;
      toast("settings saved — applies on the next run");
      render();
    }
  } catch (err) {
    toast(`tuning save failed: ${err.message}`);
  }
}

/* ---------- boot ---------- */
async function boot() {
  try {
    state.showLabeled = localStorage.getItem("reid-show-labeled") === "1";
    state.showIgnored = localStorage.getItem("reid-show-ignored") === "1";
    // Restore the tab the user was on, so a refresh doesn't drop them back
    // to Proposals with an unloaded Final check.
    const v = localStorage.getItem("reid-view");
    if (v === "final" || v === "proposals") state.view = v;
  } catch { /* private mode */ }
  await loadInitialState();
  if (state.view === "final") await loadFinal();
  await loadPeople();
  setInterval(pollJobs, 3000);
  await pollJobs();
}
boot();
