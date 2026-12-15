/* Satellite SRM web UI. Talks to the FastAPI backend on the same origin. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const PATCH = 128;
  // Rough CPU minutes per patch, from the README benchmarks (i5-13420H, 4 threads).
  const MIN_PER_PATCH = { 20: 2, 50: 5.5, 100: 22 };
  const BAND_COLORS = ["#ef6b6b", "#3fbf86", "#5aa7ff", "#b08cff"];

  const state = {
    info: null, file: null, scene: null, mode: "center", aoi: { mode: "center" },
    plan: null, steps: 100, jobId: null, job: null, poll: null, timer: null,
    map: null, mapOverlay: null, mapDraw: null, mapPlan: null, evaluation: null, evalTab: "bands",
  };

  // ---------- helpers ----------
  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.statusText;
      try { const body = await res.json(); detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch {}
      throw new Error(detail || `HTTP ${res.status}`);
    }
    const type = res.headers.get("content-type") || "";
    return type.includes("json") ? res.json() : res;
  }
  function toast(msg, kind = "") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("#toast-area").appendChild(el);
    setTimeout(() => el.remove(), kind === "error" ? 8000 : 4000);
  }
  const esc = (v) => String(v ?? "—").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
  const mb = (b) => `${(b / 1048576).toFixed(1)} MB`;
  const kv = (pairs) => pairs.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const clock = (s) => { s = Math.max(0, Math.floor(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60; return (h ? `${h}:` : "") + `${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}`; };
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

  // ---------- navigation ----------
  function go(step) {
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${step}`));
    $$(".step").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
    if (step === "select" && !geo()) setTimeout(() => { fitPreview(); if (state.plan) drawBox(state.plan.window); }, 30);
    if (step === "select" && state.map) setTimeout(() => { state.map.invalidateSize(); if (state.mapBounds) state.map.fitBounds(state.mapBounds, { padding: [20, 20] }); }, 50);
    window.scrollTo({ top: 0 });
  }
  function enableStep(step, on = true) { $(`.step[data-step="${step}"]`).disabled = !on; }
  function markDone(step, on = true) { $(`.step[data-step="${step}"]`).classList.toggle("done", on); }
  $$(".step").forEach((b) => b.addEventListener("click", () => !b.disabled && go(b.dataset.step)));

  // ---------- theme ----------
  const savedTheme = localStorage.getItem("srm-theme");
  if (savedTheme) document.documentElement.dataset.theme = savedTheme;
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("srm-theme", next);
  });

  // ---------- health ----------
  async function checkHealth() {
    const chip = $("#status-chip"), text = $("#status-text");
    try {
      const h = await api("/api/health");
      state.info = h.model;
      if (!h.model.demo && h.model.device === "cpu" && !state.qualityChosen) {
        selectQuality($('#quality [data-steps="20"]'));
      }
      const demo = !!h.model.demo;
      chip.className = `chip ${demo ? "chip-warn" : "chip-ok"}`;
      text.textContent = demo ? "Demo mode (bicubic)" : `Model ready · ${h.model.device.toUpperCase()}`;
      $("#model-info").innerHTML = kv([
        ["Model", h.model.model], ["Device", h.model.device], ["Scale", `${h.model.scale_factor}×`],
        ["Patch", `${h.model.patch_size} px`], ["Overlap", `${h.model.overlap} px`], ["Max patches", h.model.max_patches],
      ]);
      updateQualityHint();
      return true;
    } catch {
      chip.className = "chip chip-err";
      text.textContent = "Backend offline";
      $("#model-info").innerHTML = kv([["Status", "Not reachable"]]);
      return false;
    }
  }

  // ---------- upload ----------
  const dz = $("#dropzone"), fileInput = $("#file-input");
  function setFile(f) {
    if (!f) return;
    if (!/\.tiff?$/i.test(f.name)) { toast("Choose a .tif or .tiff file.", "error"); return; }
    state.file = f;
    dz.classList.add("has-file");
    $("#drop-title").textContent = f.name;
    $("#drop-sub").textContent = `${mb(f.size)} · click to change`;
    $("#upload-btn").disabled = false;
  }
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (ev) => setFile(ev.dataTransfer.files[0]));

  $("#upload-btn").addEventListener("click", async () => {
    if (!state.file) return;
    const btn = $("#upload-btn");
    btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> Uploading and validating…`;
    const form = new FormData();
    form.append("file", state.file);
    form.append("band_order", $("#band-order").value);
    form.append("value_scale", $("#value-scale").value);
    try {
      const scene = await api("/api/scenes", { method: "POST", body: form });
      loadScene(scene);
      toast("Scene uploaded and validated.", "ok");
    } catch (e) {
      $("#scene-card").innerHTML = `<div class="alert alert-error"><strong>Upload rejected.</strong><br>${esc(e.message)}</div>`;
      toast(e.message, "error");
    } finally {
      btn.disabled = false; btn.textContent = "Upload and inspect";
    }
  });

  function loadScene(scene) {
    state.scene = scene;
    state.plan = null;
    const note = $("#capture-note");
    note.hidden = !scene.acquisition;
    if (scene.acquisition) {
      const a = scene.acquisition;
      note.textContent = `Copernicus Sentinel-2 · ${a.acquired.slice(0, 10)} · ${a.obscured_percent}% flagged by cloud, shadow or invalid-pixel checks. Verify the preview before processing.`;
    }
    const geo = !!scene.crs;
    $("#scene-card").innerHTML = `
      <div class="scene-card">
        <div class="scene-head">
          <img class="scene-thumb" src="/api/scenes/${scene.scene_id}/preview" alt="Scene thumbnail">
          <div>
            <div class="scene-title">${esc(scene.filename)}</div>
            <div class="muted small">${mb(scene.size_bytes)} · ${scene.width}×${scene.height} px</div>
            <button class="btn btn-primary" id="to-select" style="margin-top:12px">Select area →</button>
          </div>
        </div>
        <dl class="kv">${kv([
          ["CRS", scene.crs || "None (pixel-only)"],
          ["Pixel size", geo ? `${fmt(scene.resolution_x, 2)} m` : "unknown"],
          ["Bands", `${scene.bands} → ${scene.output_band_order.join(", ")}`],
          ["Band order", scene.input_band_order], ["Value scale", scene.value_scale === 1 ? "0–1" : "× 10,000"],
          ["Data type", scene.dtype], ["Full image would need", `${scene.full_image_patches} patches`],
        ])}</dl>
        ${(scene.warnings || []).map((w) => `<div class="alert alert-warn">${esc(w)}</div>`).join("")}
      </div>`;
    $("#to-select").addEventListener("click", () => go("select"));
    markDone("upload"); enableStep("select");
    setupSelection();
  }

  // ---------- selection ----------
  const stage = $("#image-stage"), img = $("#scene-preview"), box = $("#sel-box"), mapStage = $("#map-stage");
  const geo = () => !!(window.L && state.scene && state.scene.crs && state.scene.preview_bounds_wgs84);

  function setupSelection() {
    const s = state.scene;
    img.src = `/api/scenes/${s.scene_id}/preview`;
    stage.hidden = geo(); mapStage.hidden = !geo();
    if (geo()) initMap();
    if (s.acquisition && s.width > PATCH) {
      $("#px-x").value = $("#px-y").value = 0;
      $("#px-w").value = s.width;
      $("#px-h").value = s.height;
      setMode("pixel");
    } else {
      setMode("center");
    }
  }

  function setMode(mode) {
    state.mode = mode;
    $$("#view-select .tab").forEach((t) => t.classList.toggle("active", t.dataset.mode === mode));
    $("#pixel-form").hidden = mode !== "pixel";
    stage.classList.toggle("drawing", mode === "draw");
    mapStage.classList.toggle("drawing", mode === "draw");
    if (state.map) { mode === "draw" ? state.map.dragging.disable() : state.map.dragging.enable(); }
    const hints = {
      center: "Processes the central 128×128 px block of the scene (one patch).",
      draw: geo() ? "Drag on the map to draw a rectangle. It snaps outward to native pixels. Scroll to zoom." : "Drag on the image to draw a rectangle. 128×128 px = 1 patch; 248×248 px = 4 patches.",
      pixel: `Enter a window in source pixels (image is ${state.scene.width}×${state.scene.height}).`,
    };
    $("#draw-hint").textContent = hints[mode];
    if (mode === "center") state.aoi = { mode: "center" };
    if (mode === "pixel") {
      const w = state.plan?.window;
      if (w) { $("#px-x").value = w.x; $("#px-y").value = w.y; $("#px-w").value = w.width; $("#px-h").value = w.height; }
      state.aoi = pixelAoi();
    }
    if (mode !== "draw") requestPlan();
  }
  $$("#view-select .tab").forEach((t) => t.addEventListener("click", () => setMode(t.dataset.mode)));

  function pixelAoi() {
    const v = (id) => Math.max(0, parseInt($(id).value || "0", 10));
    const W = state.scene.width, H = state.scene.height;
    const width = Math.min(W, Math.max(1, v("#px-w"))), height = Math.min(H, Math.max(1, v("#px-h")));
    const x = Math.min(v("#px-x"), W - width), y = Math.min(v("#px-y"), H - height);
    return { mode: "pixel", x, y, width, height };
  }
  $$("#pixel-form input").forEach((i) => i.addEventListener("input", () => { state.aoi = pixelAoi(); requestPlanDebounced(); }));

  // Draw on the (unwarped) preview image for rasters without CRS.
  let drag = null;
  function toSource(ev) {
    const r = img.getBoundingClientRect();
    const fx = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
    const fy = Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height));
    return [Math.round(fx * state.scene.width), Math.round(fy * state.scene.height)];
  }
  img.draggable = false;
  img.addEventListener("dragstart", (ev) => ev.preventDefault());
  // Scale small previews up (nearest-neighbour) so they are easy to draw on.
  function fitPreview() {
    if (!img.naturalWidth) return;
    const avail = stage.parentElement.clientWidth - 2, maxH = Math.max(320, window.innerHeight * 0.62);
    const k = Math.min(avail / img.naturalWidth, maxH / img.naturalHeight);
    img.style.width = `${Math.floor(img.naturalWidth * k)}px`;
    img.style.height = `${Math.floor(img.naturalHeight * k)}px`;
  }
  stage.addEventListener("pointerdown", (ev) => {
    if (state.mode !== "draw") return;
    ev.preventDefault();
    stage.setPointerCapture(ev.pointerId);
    drag = { a: toSource(ev) }; drag.b = drag.a;
  });
  stage.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    drag.b = toSource(ev);
    const [x0, y0] = drag.a, [x1, y1] = drag.b;
    drawBox({ x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) }, true);
  });
  stage.addEventListener("pointerup", () => {
    if (!drag) return;
    const [x0, y0] = drag.a, [x1, y1] = drag.b;
    drag = null;
    let w = Math.abs(x1 - x0), h = Math.abs(y1 - y0);
    let x = Math.min(x0, x1), y = Math.min(y0, y1);
    if (w < 4 || h < 4) { // a click: place a 128×128 window centred on it
      w = Math.min(PATCH, state.scene.width); h = Math.min(PATCH, state.scene.height);
      x = Math.min(Math.max(0, x0 - w / 2), state.scene.width - w); y = Math.min(Math.max(0, y0 - h / 2), state.scene.height - h);
    }
    state.aoi = { mode: "pixel", x: Math.round(x), y: Math.round(y), width: Math.round(w), height: Math.round(h) };
    requestPlan();
  });
  function drawBox(win, live = false, bad = false) {
    if (geo() || !win) { box.hidden = true; return; }
    const r = img.getBoundingClientRect(), sx = r.width / state.scene.width, sy = r.height / state.scene.height;
    Object.assign(box.style, { left: `${win.x * sx}px`, top: `${win.y * sy}px`, width: `${win.width * sx}px`, height: `${win.height * sy}px` });
    box.classList.toggle("bad", bad);
    box.hidden = false;
    if (live) box.classList.remove("bad");
  }
  window.addEventListener("resize", debounce(() => { fitPreview(); if (state.plan) drawBox(state.plan.window); }, 100));
  img.addEventListener("load", () => { fitPreview(); if (state.plan) drawBox(state.plan.window); });

  // Leaflet map for georeferenced rasters.
  function initMap() {
    const [w, s, e, n] = state.scene.preview_bounds_wgs84;
    const bounds = [[s, w], [n, e]];
    if (!window.L) { mapStage.innerHTML = `<div class="alert alert-warn">Map library could not load (offline?). Use Center or Pixel coordinates.</div>`; return; }
    if (!state.map) {
      state.map = L.map(mapStage, { zoomControl: true, attributionControl: true });
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
        maxZoom: 19, attribution: "Imagery © Esri",
      }).addTo(state.map);
      let start = null;
      state.map.on("mousedown", (ev) => {
        if (state.mode !== "draw") return;
        start = ev.latlng;
        if (state.mapDraw) state.mapDraw.remove();
        state.mapDraw = L.rectangle([start, start], { color: "#f2a33a", weight: 1, dashArray: "4 4", fillOpacity: .1, interactive: false }).addTo(state.map);
      });
      state.map.on("mousemove", (ev) => { if (start && state.mapDraw) state.mapDraw.setBounds([start, ev.latlng]); });
      state.map.on("mouseup", (ev) => {
        if (!start) return;
        const b = L.latLngBounds(start, ev.latlng); start = null;
        if (b.getNorth() === b.getSouth() || b.getEast() === b.getWest()) return;
        state.aoi = { mode: "bbox", bbox: [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()] };
        requestPlan();
      });
    }
    if (state.mapOverlay) state.mapOverlay.remove();
    state.mapOverlay = L.imageOverlay(`/api/scenes/${state.scene.scene_id}/preview`, bounds, { opacity: .95, interactive: false }).addTo(state.map);
    state.mapBounds = bounds;
    // The map may be created while its view is hidden; go("select") refits it once visible.
    state.map.invalidateSize();
    state.map.fitBounds(bounds, { padding: [20, 20] });
  }
  function drawMapPlan(plan, bad) {
    if (!state.map || !plan?.bounds_wgs84) return;
    const [w, s, e, n] = plan.bounds_wgs84;
    if (state.mapPlan) state.mapPlan.remove();
    state.mapPlan = L.rectangle([[s, w], [n, e]], { color: bad ? "#ef6b6b" : "#f2a33a", weight: 2, fillOpacity: .15, interactive: false }).addTo(state.map);
    if (state.mapDraw) { state.mapDraw.remove(); state.mapDraw = null; }
  }

  // Plan preview.
  let planSeq = 0;
  async function requestPlan() {
    if (!state.scene) return;
    const seq = ++planSeq;
    $("#run-btn").disabled = true;
    try {
      const plan = await api(`/api/scenes/${state.scene.scene_id}/plan`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(state.aoi),
      });
      if (seq !== planSeq) return;
      state.plan = plan;
      renderPlan(plan);
      drawBox(plan.window); drawMapPlan(plan);
      $("#run-btn").disabled = false;
    } catch (e) {
      if (seq !== planSeq) return;
      state.plan = null;
      $("#plan-body").innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
      if (state.aoi.mode === "pixel") drawBox(state.aoi, false, true);
    }
  }
  const requestPlanDebounced = debounce(requestPlan, 250);

  function renderPlan(p) {
    const max = state.info?.max_patches ?? 4, w = p.window;
    const cells = Array.from({ length: Math.max(max, p.patches) }, (_, i) => `<span class="${i < p.patches ? "on" : ""}"></span>`).join("");
    const minutes = Math.round(MIN_PER_PATCH[state.steps] * p.patches);
    $("#plan-body").innerHTML = `
      <div class="budget"><div class="big-num">${p.patches}<span class="muted small"> / ${max} patches</span></div>
        <div class="budget-cells ${p.patches > max ? "over" : ""}">${cells}</div></div>
      <dl class="kv">${kv([
        ["Window", `x ${w.x}, y ${w.y}`], ["Input size", `${w.width} × ${w.height} px`],
        ["Output size", `${p.output_width} × ${p.output_height} px`],
        ["Resolution", p.crs ? `${p.input_resolution_m} m → ${p.output_resolution_m} m grid` : "unknown (no CRS)"],
        ["Padding", p.padding_right || p.padding_bottom ? `+${p.padding_right} / +${p.padding_bottom} px (removed after)` : "none"],
        ["Est. CPU time", state.info?.demo ? "seconds (demo)" : `≈ ${minutes < 1 ? "<1" : minutes} min`],
      ])}</dl>`;
  }

  // Quality.
  function updateQualityHint() {
    const t = MIN_PER_PATCH[state.steps];
    $("#quality-hint").textContent = state.info?.demo
      ? "Demo mode uses bicubic interpolation, so quality has no effect."
      : `≈ ${t} min per patch on a typical laptop CPU. More steps can add detail, but don't guarantee accuracy.`;
  }
  function selectQuality(b) {
    state.steps = Number(b.dataset.steps);
    $$("#quality button").forEach((x) => x.classList.toggle("active", x === b));
    updateQualityHint();
    if (state.plan) renderPlan(state.plan);
  }
  $$("#quality button").forEach((b) => b.addEventListener("click", () => {
    state.qualityChosen = true;
    selectQuality(b);
  }));

  // ---------- run ----------
  $("#run-btn").addEventListener("click", async () => {
    const btn = $("#run-btn");
    btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> Submitting…`;
    try {
      const job = await api("/api/super-resolve", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_id: state.scene.scene_id, aoi: state.aoi, sampling_steps: state.steps }),
      });
      markDone("select");
      openJob(job.job_id);
      refreshJobs();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false; btn.textContent = "Run super-resolution";
    }
  });

  function stopPolling() { clearInterval(state.poll); clearInterval(state.timer); state.poll = state.timer = null; }

  async function openJob(jobId) {
    stopPolling();
    state.jobId = jobId; state.evaluation = null;
    highlightJob();
    let job;
    try { job = await api(`/api/jobs/${jobId}`); } catch (e) { toast(e.message, "error"); return; }
    if (state.jobId !== jobId) return;
    if (job.status === "completed") { showResults(job); return; }
    enableStep("run"); go("run"); renderRun(job);
    if (job.status === "failed") return;
    let pending = false;
    state.poll = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const j = await api(`/api/jobs/${jobId}`);
        if (state.jobId !== jobId) return;
        renderRun(j);
        if (j.status === "completed") { stopPolling(); refreshJobs(); toast("Super-resolution finished.", "ok"); showResults(j); }
        if (j.status === "failed") { stopPolling(); refreshJobs(); }
      } catch {
        if (state.jobId === jobId) $("#run-message").textContent = "Connection interrupted. Retrying…";
      } finally {
        pending = false;
      }
    }, 2000);
    state.timer = setInterval(() => renderTimer(state.job), 1000);
  }

  function renderTimer(job) {
    if (!job) return;
    const start = Date.parse(job.started_at || job.created_at);
    const end = job.completed_at ? Date.parse(job.completed_at) : Date.now();
    $("#run-timer").textContent = Number.isFinite(start) ? clock((end - start) / 1000) : "00:00";
  }

  function renderRun(job) {
    state.job = job;
    const labels = { preparing: "Preparing", queued: "Queued", processing: "Processing", completed: "Completed", failed: "Failed" };
    $("#run-status").textContent = labels[job.status] || job.status;
    $("#run-message").textContent = job.message || "";
    const total = job.plan?.patches ?? 0;
    $("#run-patches").textContent = `${job.patches_completed ?? 0} / ${total}`;
    $("#run-steps").textContent = job.sampling_steps ?? "—";
    $("#run-size").textContent = job.plan ? `${job.plan.output_width}×${job.plan.output_height}` : "—";
    $("#run-id").textContent = job.job_id.slice(0, 8);
    const bar = $("#progress-bar");
    // Animate during model setup until measurable progress arrives.
    const indet = job.status === "processing" && (job.progress ?? 0) <= 5;
    bar.classList.toggle("indeterminate", indet);
    bar.style.width = indet ? "" : `${job.progress ?? 0}%`;
    bar.style.background = job.status === "failed" ? "var(--err)" : "";
    const err = $("#run-error");
    err.hidden = job.status !== "failed";
    if (job.status === "failed") err.innerHTML = `<strong>Job failed.</strong> ${esc(job.error || job.message)}`;
    renderTimer(job);
  }

  // ---------- results ----------
  function showResults(job) {
    state.job = job;
    enableStep("run"); enableStep("results"); markDone("run"); go("results");
    const id = job.job_id;
    $("#dl-sr").href = `/api/jobs/${id}/download?product=sr`;
    $("#dl-crop").href = `/api/jobs/${id}/download?product=crop`;
    $("#dl-report").href = `/api/jobs/${id}/evaluation/report`;
    $("#img-after").src = `/api/jobs/${id}/preview?product=sr`;
    setCompare(document.querySelector("#compare-mode .active").dataset.cmp);
    setSlider(50);
    const p = job.plan || {}, w = p.window || {};
    $("#result-sub").textContent = `${job.filename} · ${w.width}×${w.height} px → ${p.output_width}×${p.output_height} px`;
    $("#result-kv").innerHTML = kv([
      ["Source", job.filename], ["Window", w.width ? `x ${w.x}, y ${w.y}, ${w.width}×${w.height}` : "—"],
      ["Output", `${p.output_width}×${p.output_height} px`],
      ["Grid", p.crs ? `${p.output_resolution_m} m · ${p.crs}` : "no CRS"],
      ["Patches", p.patches], ["Sampling steps", job.sampling_steps],
      ["Inference time", job.inference_seconds ? clock(job.inference_seconds) : "—"],
      ["Per patch", job.seconds_per_patch ? `${job.seconds_per_patch.toFixed(1)} s` : "—"],
      ["Completed", job.completed_at ? new Date(job.completed_at).toLocaleString() : "—"],
    ]);
    loadEvaluation(id);
  }

  function setCompare(which) {
    $$("#compare-mode button").forEach((b) => b.classList.toggle("active", b.dataset.cmp === which));
    if (!state.job) return;
    $("#img-before").src = `/api/jobs/${state.job.job_id}/preview?product=${which}`;
    $("#tag-left").textContent = which === "crop" ? "Input pixels (10 m)" : "Bicubic 4×";
  }
  $$("#compare-mode button").forEach((b) => b.addEventListener("click", () => setCompare(b.dataset.cmp)));

  const cmp = $("#compare");
  function setSlider(pct) {
    pct = Math.min(100, Math.max(0, pct));
    $("#compare-before").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("#compare-handle").style.left = `${pct}%`;
  }
  let sliding = false;
  const slideTo = (ev) => { const r = cmp.getBoundingClientRect(); setSlider(((ev.clientX - r.left) / r.width) * 100); };
  cmp.addEventListener("pointerdown", (ev) => { sliding = true; cmp.setPointerCapture(ev.pointerId); slideTo(ev); });
  cmp.addEventListener("pointermove", (ev) => sliding && slideTo(ev));
  cmp.addEventListener("pointerup", () => { sliding = false; });
  $("#zoom").addEventListener("input", (ev) => { cmp.style.width = `${ev.target.value * 100}%`; });

  // ---------- evaluation ----------
  async function loadEvaluation(id) {
    $("#eval-body").innerHTML = `<p class="muted"><span class="spinner"></span> Computing evaluation…</p>`;
    try {
      state.evaluation = await api(`/api/jobs/${id}/evaluation`);
      renderEval();
    } catch (e) {
      $("#eval-body").innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
    }
  }
  $$("#eval-tabs .tab").forEach((t) => t.addEventListener("click", () => {
    state.evalTab = t.dataset.tab;
    $$("#eval-tabs .tab").forEach((x) => x.classList.toggle("active", x === t));
    renderEval();
  }));

  function renderEval() {
    const ev = state.evaluation; if (!ev) return;
    const body = $("#eval-body");
    const tab = state.evalTab;
    if (tab === "bands") {
      body.innerHTML = `
        <table class="data"><thead><tr><th>Band</th><th>Input mean</th><th>Output mean</th><th>Δ mean</th><th>Input std</th><th>Output std</th><th>Output min</th><th>Output max</th></tr></thead>
        <tbody>${ev.band_analysis.map((b) => {
          const d = (b.output_stats.mean ?? 0) - (b.input_stats.mean ?? 0);
          return `<tr><td><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${BAND_COLORS[ev.band_analysis.indexOf(b)]};margin-right:8px"></i>${esc(b.name)}</td>
            <td>${fmt(b.input_stats.mean)}</td><td>${fmt(b.output_stats.mean)}</td><td>${d >= 0 ? "+" : ""}${fmt(d)}</td>
            <td>${fmt(b.input_stats.std)}</td><td>${fmt(b.output_stats.std)}</td><td>${fmt(b.output_stats.min)}</td><td>${fmt(b.output_stats.max)}</td></tr>`;
        }).join("")}</tbody></table>
        <div class="alert alert-info">No high-resolution reference is available, so PSNR, SSIM, RMSE and MAE are not computed. Values are reflectance (0–1). A small Δ mean indicates the model preserved each band's overall brightness.</div>`;
    } else if (tab === "spatial") {
      const s = ev.spatial_detail, names = ev.band_analysis.map((b) => b.short || b.name);
      const row = (label, key, d = 5) => `<tr><td>${label}</td>${[0, 1, 2, 3].map((i) =>
        `<td>${fmt(s.bicubic[i][key], d)}</td><td><strong>${fmt(s.output[i][key], d)}</strong></td>`).join("")}</tr>`;
      body.innerHTML = `
        <table class="data"><thead><tr><th rowspan="2">Metric</th>${names.map((n) => `<th colspan="2" style="text-align:center">${esc(n)}</th>`).join("")}</tr>
        <tr>${names.map(() => `<th>Bicubic</th><th>SR</th>`).join("")}</tr></thead>
        <tbody>${row("Mean gradient", "mean_gradient")}${row("Edge density", "edge_density")}${row("High-frequency energy", "high_frequency_energy", 6)}${row("Local contrast (std)", "local_contrast")}</tbody></table>
        <p class="note">${esc(s.note)}</p>`;
    } else if (tab === "spectral") {
      body.innerHTML = `<div class="legend"><span><i style="background:var(--text-muted)"></i>Input</span><span><i style="background:var(--accent)"></i>SR output</span></div>
        <div class="hist-grid">${ev.band_analysis.map((b, i) => histogram(b.name, ev.spectral.input.per_band[i], ev.spectral.output.per_band[i], ev.spectral.spectral_error.per_band_mean[i])).join("")}</div>
        <p class="note">${esc(ev.spectral.spectral_error.note)}</p>`;
    } else if (tab === "model") {
      const m = ev.model_info, d = ev.dataset_info, g = ev.georeferencing, pi = ev.patch_info;
      body.innerHTML = `<div class="grid-2">
        <div><h3>Model</h3><dl class="kv">${kv([["Model", m.model], ["Architecture", m.architecture], ["Components", m.components.join(" + ")],
          ["Input", m.input], ["Band order", m.input_band_order], ["Scale", m.scale_factor], ["Grid", `${m.input_resolution} → ${m.output_grid}`],
          ["Parameters", m.approximate_parameters], ["Sampler", m.sampling_method], ["Steps used", m.sampling_steps_used]])}</dl></div>
        <div><h3>Output</h3><dl class="kv">${kv([["Patch size", `${pi.patch_size} px`], ["Overlap", `${pi.overlap} px`], ["Patches used", pi.patches_used],
          ["Dimensions", pi.output_dimensions], ["CRS", g.crs || "none"], ["Pixel size", `${fmt(g.resolution_x, 3)} × ${fmt(g.resolution_y, 3)}`]])}</dl>
          <h3 class="mt">Training data</h3><dl class="kv">${kv([["Dataset", d.dataset], ["Purpose", d.purpose], ["HR reference", d.hr_reference], ["Published", d.publication_year]])}</dl></div>
      </div>`;
    } else {
      body.innerHTML = `<ul class="limit-list">${ev.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>
        <div class="alert alert-warn">${esc(ev.uncertainty.message)}</div>`;
    }
  }

  function histogram(name, a, b, err) {
    const W = 320, H = 120;
    if (!a.bin_edges.length || !b.bin_edges.length) return `<div class="hist"><div class="hist-title">${esc(name)}</div><p class="muted small">No valid pixels.</p></div>`;
    const lo = Math.min(a.bin_edges[0], b.bin_edges[0]), hi = Math.max(a.bin_edges.at(-1), b.bin_edges.at(-1)) || lo + 1;
    const norm = (h) => { const t = h.counts.reduce((x, y) => x + y, 0) || 1; return h.counts.map((c) => c / t); };
    const na = norm(a), nb = norm(b), peak = Math.max(...na, ...nb) || 1;
    const path = (h, n) => {
      const pts = n.map((v, i) => { const mid = (h.bin_edges[i] + h.bin_edges[i + 1]) / 2; return [((mid - lo) / (hi - lo)) * W, H - (v / peak) * (H - 6)]; });
      return `M${pts[0][0].toFixed(1)},${H} ` + pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L${pts.at(-1)[0].toFixed(1)},${H} Z`;
    };
    return `<div class="hist"><div class="hist-title"><strong>${esc(name)}</strong><span class="muted mono">|Δμ| ${fmt(err, 5)}</span></div>
      <svg viewBox="0 0 ${W} ${H + 16}" width="100%" role="img" aria-label="${esc(name)} histogram">
        <path d="${path(a, na)}" fill="var(--text-muted)" fill-opacity=".25" stroke="var(--text-muted)" stroke-width="1"/>
        <path d="${path(b, nb)}" fill="var(--accent)" fill-opacity=".25" stroke="var(--accent)" stroke-width="1.2"/>
        <text x="0" y="${H + 13}" font-size="9" fill="var(--text-muted)" font-family="var(--mono)">${lo.toFixed(3)}</text>
        <text x="${W}" y="${H + 13}" font-size="9" fill="var(--text-muted)" text-anchor="end" font-family="var(--mono)">${hi.toFixed(3)}</text>
      </svg></div>`;
  }

  // ---------- job history ----------
  async function refreshJobs() {
    let jobs = [];
    try { jobs = await api("/api/jobs"); } catch { return; }
    const list = $("#job-list");
    if (!jobs.length) { list.innerHTML = `<li class="empty">No jobs yet.</li>`; return; }
    list.innerHTML = jobs.map((j) => `
      <li class="job-item" data-id="${j.job_id}" tabindex="0">
        <span class="job-name" title="${esc(j.filename)}">${esc(j.filename)}</span>
        <button class="job-del" data-del="${j.job_id}" title="Delete job" aria-label="Delete job">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg></button>
        <span class="job-meta"><span class="badge badge-${j.status}">${j.status}</span>${j.plan ? `${j.plan.window.width}×${j.plan.window.height}` : ""} · ${j.sampling_steps ?? ""} steps</span>
      </li>`).join("");
    highlightJob();
  }
  function highlightJob() { $$(".job-item").forEach((li) => li.classList.toggle("active", li.dataset.id === state.jobId)); }
  $("#job-list").addEventListener("click", async (ev) => {
    const del = ev.target.closest("[data-del]");
    if (del) {
      ev.stopPropagation();
      if (!confirm("Delete this job and its output files?")) return;
      try {
        await api(`/api/jobs/${del.dataset.del}`, { method: "DELETE" });
        if (state.jobId === del.dataset.del) { stopPolling(); state.jobId = null; enableStep("results", false); go(state.scene ? "select" : "upload"); }
        toast("Job deleted.", "ok"); refreshJobs();
      } catch (e) { toast(e.message, "error"); }
      return;
    }
    const item = ev.target.closest(".job-item");
    if (item) openJob(item.dataset.id);
  });
  $("#job-list").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && ev.target.classList.contains("job-item")) openJob(ev.target.dataset.id); });
  $("#refresh-jobs").addEventListener("click", refreshJobs);

  window.setupSatellitePicker(api, (scene) => {
    loadScene(scene);
    go("select");
  });

  // ---------- boot ----------
  (async function boot() {
    const ok = await checkHealth();
    refreshJobs();
    if (!ok) {
      toast("Backend not reachable. Start it with start.bat (Windows) or: python -m uvicorn backend.main:app", "error");
      const retry = setInterval(async () => { if (await checkHealth()) { clearInterval(retry); refreshJobs(); toast("Backend connected.", "ok"); } }, 5000);
    }
  })();
})();
