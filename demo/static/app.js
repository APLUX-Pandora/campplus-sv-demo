(() => {
  "use strict";

  const state = {
    samples: [],
    defaultThreshold: 0.33,
    verifyLastScore: null,
    identifyLastData: null,
    slotA: { sampleId: null, blob: null, name: "" },
    slotB: { sampleId: null, blob: null, name: "" },
    enrollBlobs: [],
    identifySlot: { sampleId: null, blob: null, name: "" },
  };

  const $ = (id) => document.getElementById(id);

  // Mode switch tabs (2 tabs: 1:1 Verify & 1:N Gallery)
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-tab").forEach((b) => {
        b.setAttribute("aria-selected", "false");
        b.removeAttribute("aria-current");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.setAttribute("aria-selected", "true");
      btn.setAttribute("aria-current", "page");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  async function drawWaveform(canvas, urlOrBlob) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    try {
      const buf = urlOrBlob instanceof Blob
        ? await urlOrBlob.arrayBuffer()
        : await (await fetch(urlOrBlob)).arrayBuffer();
      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const decoded = await audioCtx.decodeAudioData(buf.slice(0));
      const data = decoded.getChannelData(0);
      audioCtx.close();

      const w = canvas.width;
      const h = canvas.height;
      const mid = h / 2;
      const step = Math.max(1, Math.floor(data.length / w));
      ctx.fillStyle = "#6044bd";
      for (let x = 0; x < w; x++) {
        let min = 1.0;
        let max = -1.0;
        const start = x * step;
        for (let i = 0; i < step && start + i < data.length; i++) {
          const v = data[start + i];
          if (v < min) min = v;
          if (v > max) max = v;
        }
        const y = mid + min * mid * 0.88;
        const barH = Math.max(1, (max - min) * mid * 0.88);
        ctx.fillRect(x, y, 1, barH);
      }
    } catch (_) {
      ctx.fillStyle = "#67728a";
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText("Waveform preview unavailable for this format", 12, canvas.height / 2 + 4);
    }
  }

  function setVerifySlot(slotKey, { sampleId = null, blob = null, name = "" }) {
    const isA = slotKey === "a";
    const slot = isA ? state.slotA : state.slotB;
    slot.sampleId = sampleId;
    slot.blob = blob;
    slot.name = name;

    const player = $(isA ? "player-a" : "player-b");
    const meta = $(isA ? "meta-a" : "meta-b");
    const wave = $(isA ? "wave-a" : "wave-b");
    const sel = $(isA ? "sample-a" : "sample-b");

    if (sampleId) {
      const url = "/api/samples/" + encodeURIComponent(sampleId);
      player.src = url;
      meta.textContent = name || sampleId;
      sel.value = sampleId;
      drawWaveform(wave, url);
    } else if (blob) {
      const url = URL.createObjectURL(blob);
      player.src = url;
      meta.textContent = name || "Uploaded clip";
      sel.value = "";
      drawWaveform(wave, blob);
    }
  }

  function renderMetrics(container, items) {
    container.innerHTML = "";
    items.forEach(([label, value]) => {
      const box = document.createElement("div");
      box.className = "metric";
      const small = document.createElement("small");
      small.textContent = label;
      const strong = document.createElement("strong");
      strong.textContent = value;
      box.appendChild(small);
      box.appendChild(strong);
      container.appendChild(box);
    });
  }

  function updateVerifyDisplay(score) {
    const th = parseFloat($("verify-threshold").value);
    const isSame = score >= th;
    $("verify-score").textContent = score.toFixed(4);
    const badge = $("verify-badge");
    badge.textContent = isSame ? "Same Speaker" : "Different Speaker";
    badge.className = "status-badge " + (isSame ? "badge-same" : "badge-diff");

    const pct = Math.max(0, Math.min(100, score * 100));
    const thPct = Math.max(0, Math.min(100, th * 100));
    const fill = $("verify-gauge-fill");
    fill.style.width = pct + "%";
    fill.style.background = isSame ? "#15803d" : "#b91c1c";
    $("verify-gauge-marker").style.left = `calc(${thPct}% - 1.5px)`;
    $("verify-gauge-th-label").textContent = `Threshold ${th.toFixed(2)}`;
  }

  async function runVerify() {
    $("verify-error").textContent = "";
    const fd = new FormData();
    if (state.slotA.blob) fd.append("audio_a", state.slotA.blob, state.slotA.name || "a.wav");
    else if (state.slotA.sampleId) fd.append("sample_a", state.slotA.sampleId);
    else {
      $("verify-error").textContent = "Please choose Audio A.";
      return;
    }

    if (state.slotB.blob) fd.append("audio_b", state.slotB.blob, state.slotB.name || "b.wav");
    else if (state.slotB.sampleId) fd.append("sample_b", state.slotB.sampleId);
    else {
      $("verify-error").textContent = "Please choose Audio B.";
      return;
    }

    fd.append("threshold", $("verify-threshold").value);

    const btn = $("btn-verify");
    btn.disabled = true;
    btn.textContent = "Verifying…";
    $("verify-status").textContent = "Running on-device verification…";
    try {
      const resp = await fetch("/api/verify", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        $("verify-error").textContent = data.detail || "Verification failed";
        $("verify-status").textContent = "Verification failed.";
        return;
      }
      state.verifyLastScore = data.score;
      $("verify-result").classList.remove("hidden");
      updateVerifyDisplay(data.score);
      const metricItems = [["Inference time", `${data.elapsed_ms} ms`]];
      if (data.audio_duration_s) metricItems.push(["Audio duration", `${data.audio_duration_s} s`]);
      if (data.rtf !== null && data.rtf !== undefined) metricItems.push(["Inference RTF", String(data.rtf)]);
      renderMetrics($("verify-metrics"), metricItems);
      $("verify-status").textContent = `Compared ${data.label_a} vs ${data.label_b}.`;
    } catch (err) {
      $("verify-error").textContent = String(err);
      $("verify-status").textContent = "Verification failed.";
    } finally {
      btn.disabled = false;
      btn.textContent = "Verify Speakers";
    }
  }

  async function refreshGallery() {
    const resp = await fetch("/api/gallery");
    const data = await resp.json();
    const list = $("gallery-list");
    list.innerHTML = "";
    const speakers = data.speakers || [];
    $("gallery-count").textContent = `${speakers.length} speaker${speakers.length === 1 ? "" : "s"}`;

    if (speakers.length === 0) {
      const empty = document.createElement("div");
      empty.className = "state";
      empty.textContent = "Gallery is empty. Enroll a speaker below.";
      list.appendChild(empty);
      return;
    }

    speakers.forEach((sp) => {
      const row = document.createElement("div");
      row.className = "speaker-item";

      const left = document.createElement("div");
      left.className = "speaker-meta";
      const nameEl = document.createElement("strong");
      nameEl.textContent = sp.speaker_id;
      left.appendChild(nameEl);

      const sub = document.createElement("span");
      sub.className = "speaker-sub";
      const clips = (sp.metadata && sp.metadata.clips) ? Number(sp.metadata.clips) : 1;
      const lang = sp.metadata && sp.metadata.lang ? ` · ${String(sp.metadata.lang).toUpperCase()}` : "";
      sub.textContent = `${clips} clip${clips === 1 ? "" : "s"}${lang}`;
      left.appendChild(sub);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-sm btn-danger";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        await fetch("/api/gallery/" + encodeURIComponent(sp.speaker_id), { method: "DELETE" });
        await refreshGallery();
      });

      row.appendChild(left);
      row.appendChild(delBtn);
      list.appendChild(row);
    });
  }

  async function runEnroll() {
    $("enroll-error").textContent = "";
    const name = $("enroll-name").value.trim();
    if (!name) {
      $("enroll-error").textContent = "Enter a speaker name.";
      return;
    }
    const fd = new FormData();
    fd.append("name", name);

    const fileInput = $("enroll-files");
    for (const f of fileInput.files) fd.append("files", f, f.name);
    for (const rec of state.enrollBlobs) fd.append("files", rec.blob, rec.name);
    const sampleId = $("enroll-sample").value;
    if (sampleId) fd.append("sample_ids", sampleId);

    if (!fileInput.files.length && !state.enrollBlobs.length && !sampleId) {
      $("enroll-error").textContent = "Choose a sample or upload audio.";
      return;
    }

    const btn = $("btn-enroll");
    btn.disabled = true;
    btn.textContent = "Enrolling…";
    try {
      const resp = await fetch("/api/gallery/enroll", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        $("enroll-error").textContent = data.detail || "Enroll failed";
        return;
      }
      $("enroll-name").value = "";
      fileInput.value = "";
      state.enrollBlobs = [];
      $("meta-enroll").textContent = `Enrolled "${data.speaker_id}" (${data.clips} clip(s), ${data.elapsed_ms} ms)`;
      await refreshGallery();
    } catch (err) {
      $("enroll-error").textContent = String(err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Enroll";
    }
  }

  function setIdentifySample(sampleId, label) {
    state.identifySlot = { sampleId, blob: null, name: label };
    $("identify-sample").value = sampleId;
    $("player-identify").src = "/api/samples/" + encodeURIComponent(sampleId);
    $("meta-identify").textContent = label;
  }

  function renderIdentifyDisplay(data) {
    const th = parseFloat($("identify-threshold").value);
    const candidates = data.candidates || [];
    const top = candidates.length > 0 ? candidates[0] : null;
    const matched = Boolean(top && top.score >= th);
    const label = matched ? top.speaker_id : "Unknown";

    $("identify-result").classList.remove("hidden");
    $("identify-label").textContent = label;
    const badge = $("identify-badge");
    badge.textContent = matched
      ? `Matched (${top.score.toFixed(4)})`
      : `Unknown (best ${top ? top.score.toFixed(4) : "0.0000"})`;
    badge.className = "status-badge " + (matched ? "badge-same" : "badge-unknown");

    const bars = $("identify-bars");
    bars.innerHTML = "";
    candidates.forEach((c) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      const pct = Math.max(0, Math.min(100, c.score * 100));
      const nameSpan = document.createElement("span");
      nameSpan.className = "bar-name";
      nameSpan.textContent = c.speaker_id;

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill" + (c.score < th ? " below" : "");
      fill.style.width = pct + "%";
      track.appendChild(fill);

      const valSpan = document.createElement("span");
      valSpan.className = "bar-val";
      valSpan.textContent = c.score.toFixed(4);

      row.appendChild(nameSpan);
      row.appendChild(track);
      row.appendChild(valSpan);
      bars.appendChild(row);
    });

    const metricItems = [
      ["Inference time", `${data.elapsed_ms} ms`],
      ["Threshold", th.toFixed(2)],
    ];
    if (data.rtf !== null && data.rtf !== undefined) {
      metricItems.push(["Inference RTF", String(data.rtf)]);
    }
    renderMetrics($("identify-metrics"), metricItems);
  }

  async function runIdentify() {
    $("identify-error").textContent = "";
    const fd = new FormData();
    if (state.identifySlot.blob) {
      fd.append("audio", state.identifySlot.blob, state.identifySlot.name || "query.wav");
    } else if (state.identifySlot.sampleId) {
      fd.append("sample_id", state.identifySlot.sampleId);
    } else {
      $("identify-error").textContent = "Select or upload query audio.";
      return;
    }
    fd.append("threshold", $("identify-threshold").value);
    fd.append("top_k", "5");

    const btn = $("btn-identify");
    btn.disabled = true;
    btn.textContent = "Identifying…";
    try {
      const resp = await fetch("/api/gallery/identify", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        $("identify-error").textContent = data.detail || "Identify failed";
        return;
      }
      state.identifyLastData = data;
      renderIdentifyDisplay(data);
    } catch (err) {
      $("identify-error").textContent = String(err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Identify";
    }
  }

  function populateSelect(selectEl, samples) {
    selectEl.innerHTML = '<option value="">— Built-in sample —</option>';
    samples.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label;
      selectEl.appendChild(opt);
    });
  }

  function findSample(id) {
    return state.samples.find((s) => s.id === id) || null;
  }

  // Event bindings
  $("verify-threshold").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    $("verify-threshold-val").textContent = val.toFixed(2);
    if (state.verifyLastScore !== null) updateVerifyDisplay(state.verifyLastScore);
  });

  $("identify-threshold").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    $("identify-threshold-val").textContent = val.toFixed(2);
    if (state.identifyLastData !== null) renderIdentifyDisplay(state.identifyLastData);
  });

  $("preset-same").addEventListener("click", () => {
    const s1a = findSample("speaker1_a_cn_16k.wav") || state.samples[0];
    const s1b = findSample("speaker1_b_cn_16k.wav") || state.samples[1];
    if (!s1a || !s1b) return;
    $("preset-same").setAttribute("aria-pressed", "true");
    $("preset-diff").setAttribute("aria-pressed", "false");
    setVerifySlot("a", { sampleId: s1a.id, name: s1a.label });
    setVerifySlot("b", { sampleId: s1b.id, name: s1b.label });
    runVerify();
  });

  $("preset-diff").addEventListener("click", () => {
    const s1a = findSample("speaker1_a_cn_16k.wav") || state.samples[0];
    const s2a = findSample("speaker2_a_cn_16k.wav") || state.samples[2];
    if (!s1a || !s2a) return;
    $("preset-same").setAttribute("aria-pressed", "false");
    $("preset-diff").setAttribute("aria-pressed", "true");
    setVerifySlot("a", { sampleId: s1a.id, name: s1a.label });
    setVerifySlot("b", { sampleId: s2a.id, name: s2a.label });
    runVerify();
  });

  $("preset-id-known").addEventListener("click", () => {
    const s = findSample("speaker1_b_cn_16k.wav");
    if (!s) return;
    $("preset-id-known").setAttribute("aria-pressed", "true");
    $("preset-id-unknown").setAttribute("aria-pressed", "false");
    setIdentifySample(s.id, s.label);
    runIdentify();
  });

  $("preset-id-unknown").addEventListener("click", () => {
    const s = findSample("speaker6_unregistered_en_16k.wav");
    if (!s) return;
    $("preset-id-known").setAttribute("aria-pressed", "false");
    $("preset-id-unknown").setAttribute("aria-pressed", "true");
    setIdentifySample(s.id, s.label);
    runIdentify();
  });

  ["a", "b"].forEach((k) => {
    $("sample-" + k).addEventListener("change", (e) => {
      const id = e.target.value;
      if (!id) return;
      const label = e.target.selectedOptions[0].textContent;
      setVerifySlot(k, { sampleId: id, name: label });
    });
    $("file-" + k).addEventListener("change", (e) => {
      const f = e.target.files[0];
      if (f) setVerifySlot(k, { blob: f, name: f.name });
    });
  });

  $("btn-verify").addEventListener("click", runVerify);

  $("enroll-files").addEventListener("change", (e) => {
    $("meta-enroll").textContent = `${e.target.files.length} file(s) ready to enroll`;
  });

  $("btn-enroll").addEventListener("click", runEnroll);

  $("btn-export-gallery").addEventListener("click", () => {
    window.location.href = "/api/gallery/export";
  });

  $("file-import-gallery").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    $("enroll-error").textContent = "";
    const fd = new FormData();
    fd.append("file", f, f.name);
    try {
      const resp = await fetch("/api/gallery/import", { method: "POST", body: fd });
      let data = {};
      try {
        data = await resp.json();
      } catch (_) {
        data = {};
      }
      if (!resp.ok) {
        $("enroll-error").textContent = data.detail || `Import failed (HTTP ${resp.status})`;
        return;
      }
      $("meta-enroll").textContent = `Imported ${data.imported ?? 0} speaker(s) from ${f.name}`;
      await refreshGallery();
    } catch (err) {
      $("enroll-error").textContent = `Import failed: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      e.target.value = "";
    }
  });

  $("identify-sample").addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id) return;
    $("preset-id-known").setAttribute("aria-pressed", "false");
    $("preset-id-unknown").setAttribute("aria-pressed", "false");
    setIdentifySample(id, e.target.selectedOptions[0].textContent);
  });

  $("identify-file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    $("preset-id-known").setAttribute("aria-pressed", "false");
    $("preset-id-unknown").setAttribute("aria-pressed", "false");
    state.identifySlot = { sampleId: null, blob: f, name: f.name };
    $("player-identify").src = URL.createObjectURL(f);
    $("meta-identify").textContent = "Uploaded: " + f.name;
  });

  $("btn-identify").addEventListener("click", runIdentify);

  // Initial bootstrap
  async function init() {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    state.samples = data.samples || [];
    state.defaultThreshold = data.model.default_threshold;

    $("model-status").textContent =
      `Ready · ${data.model.embedding_dim}D · ${data.model.sample_rate / 1000} kHz`;
    $("verify-threshold").value = state.defaultThreshold.toFixed(2);
    $("verify-threshold-val").textContent = state.defaultThreshold.toFixed(2);
    $("identify-threshold").value = state.defaultThreshold.toFixed(2);
    $("identify-threshold-val").textContent = state.defaultThreshold.toFixed(2);

    ["sample-a", "sample-b", "enroll-sample", "identify-sample"].forEach((id) =>
      populateSelect($(id), state.samples)
    );

    const s1a = findSample("speaker1_a_cn_16k.wav") || state.samples[0];
    const s1b = findSample("speaker1_b_cn_16k.wav") || state.samples[1];
    if (s1a && s1b) {
      setVerifySlot("a", { sampleId: s1a.id, name: s1a.label });
      setVerifySlot("b", { sampleId: s1b.id, name: s1b.label });
      setIdentifySample(s1b.id, s1b.label);
    }
    await refreshGallery();
  }

  init().catch((err) => {
    $("model-status").textContent = "Initialization failed";
    console.error(err);
  });
})();
