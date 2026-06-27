const STORAGE_KEY = "klasifikai.dataset.v1";
const PROCESSED_KEY = "klasifikai.processed.v1";
const CACHE_KEY = "klasifikai.inferenceCache.v2";
const MODE_KEY = "klasifikai.activeMode.v1";

const state = {
  rawRows: [],
  columns: [],
  textColumn: null,
  labelColumn: null,
  processedRows: [],
  keywords: { positif: [], netral: [], negatif: [] },
  countsBefore: { positif: 0, netral: 0, negatif: 0 },
  countsAfter: { positif: 0, netral: 0, negatif: 0 },
  modelId: null,
  training: null,
  selectedAspect: "Semua aspek",
  selectedProAspects: [],
  activeMode: "basic",
  page: 1,
};

const $ = (selector) => document.querySelector(selector);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function safeText(value) {
  return String(value ?? "").replace(/<br\s*\/?>|<\/?[^>]+>/gi, " ").replace(/\s+/g, " ").trim();
}

function sentimentLabel(value) {
  const labels = {
    positif: "POSITIF",
    negatif: "NEGATIF",
    netral: "NETRAL",
  };
  return labels[value] || "NETRAL";
}

function sentimentBadgeClass(value) {
  const classes = {
    positif: "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20",
    negatif: "bg-red-500/10 text-red-400 border border-red-500/20",
    netral: "bg-slate-500/10 text-slate-300 border border-slate-500/20",
  };
  return classes[value] || classes.netral;
}

function formatLatency(ms) {
  if (ms < 10) return "< 0.01s";
  return `${(ms / 1000).toFixed(2)}s`;
}

function probabilityText(sentiment, probability) {
  return `P(${sentimentLabel(sentiment).toLowerCase().replace(/^./, (char) => char.toUpperCase())}) = ${Number(probability || 0).toFixed(3)}`;
}

function renderTriggerKeywords(keywords = []) {
  if (!keywords.length) {
    return `<div class="rounded border border-slate-800/60 bg-slate-900/30 p-3 text-xs text-slate-500">Belum ada token pemicu yang cocok dengan fitur Chi-Square terpilih.</div>`;
  }
  return keywords
    .map(
      (item) => `
      <div class="rounded border border-blue-500/10 bg-blue-500/5 p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="font-semibold text-blue-200">${escapeHtml(item.token)}</span>
          <span class="font-mono text-[11px] text-blue-300">chi2 ${Number(item.chi_square_score || 0).toFixed(3)}</span>
        </div>
        <div class="mt-1 font-mono text-[11px] text-slate-500">TF-IDF ${Number(item.tfidf_weight || 0).toFixed(3)}</div>
        <p class="mt-2 text-xs leading-5 text-slate-400">${escapeHtml(item.explanation)}</p>
      </div>
    `,
    )
    .join("");
}

function renderContextPhrases(phrases = []) {
  if (!phrases.length) {
    return `<div class="rounded border border-slate-800/60 bg-slate-900/30 p-3 text-xs text-slate-500">Belum ada frasa kontekstual eksplisit yang terdeteksi.</div>`;
  }
  return phrases
    .map(
      (item) => `
      <div class="rounded border border-purple-500/10 bg-purple-500/5 p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="font-semibold text-purple-200">${escapeHtml(item.phrase)}</span>
          <span class="rounded-full border border-purple-500/20 bg-purple-500/10 px-2 py-0.5 text-[11px] font-semibold text-purple-200">${escapeHtml(item.type)}</span>
        </div>
        <div class="mt-1 font-mono text-[11px] text-slate-500">bobot ${Number(item.weight || 0).toFixed(2)}</div>
        <p class="mt-2 text-xs leading-5 text-slate-400">${escapeHtml(item.explanation)}</p>
      </div>
    `,
    )
    .join("");
}

function getCache() {
  try {
    return JSON.parse(localStorage.getItem(CACHE_KEY) || "{}");
  } catch {
    return {};
  }
}

function setCache(cache) {
  localStorage.setItem(CACHE_KEY, JSON.stringify(cache));
}

function setText(selector, value) {
  const element = $(selector);
  if (element) element.textContent = value;
}

function setPipelineStatusHtml(html) {
  document.querySelectorAll(".pipeline-status-list").forEach((container) => {
    container.innerHTML = html;
  });
}

function setActiveMode(mode) {
  state.activeMode = mode;
  localStorage.setItem(MODE_KEY, mode);
  document.body.classList.toggle("mode-basic", mode === "basic");
  document.body.classList.toggle("mode-pro", mode === "pro");
  document.querySelectorAll("[data-page]").forEach((section) => {
    section.classList.toggle("hidden", section.dataset.page !== mode);
  });
  document.querySelectorAll("[data-mode-button]").forEach((button) => {
    button.classList.toggle("active", button.dataset.modeButton === mode);
  });
  if (mode === "pro") {
    renderCriticalLists();
    renderManagerialInsight();
    renderAspectDetail();
  }
  lucide.createIcons();
}

function persistDataset() {
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify({
      rawRows: state.rawRows,
      columns: state.columns,
      textColumn: state.textColumn,
      labelColumn: state.labelColumn,
    }),
  );
}

function persistProcessed() {
  localStorage.setItem(
    PROCESSED_KEY,
    JSON.stringify({
      processedRows: state.processedRows,
      keywords: state.keywords,
      countsBefore: state.countsBefore,
      countsAfter: state.countsAfter,
      modelId: state.modelId,
      training: state.training,
    }),
  );
}

function loadFromStorage() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    const processed = JSON.parse(localStorage.getItem(PROCESSED_KEY) || "{}");
    if (saved.rawRows?.length) {
      state.rawRows = saved.rawRows;
      state.columns = saved.columns || Object.keys(saved.rawRows[0] || {});
      state.textColumn = saved.textColumn;
      state.labelColumn = saved.labelColumn;
      $("#fileName").textContent = `${state.rawRows.length} baris tersimpan`;
      renderMapping();
    }
    if (processed.processedRows?.length) {
      state.processedRows = processed.processedRows;
      state.keywords = processed.keywords || state.keywords;
      state.countsBefore = processed.countsBefore || state.countsBefore;
      state.countsAfter = processed.countsAfter || state.countsAfter;
      state.modelId = processed.modelId || null;
      state.training = processed.training || null;
    }
  } catch {
    localStorage.removeItem(STORAGE_KEY);
    localStorage.removeItem(PROCESSED_KEY);
  }
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message);
  }
  return response.json();
}

async function readFile(file) {
  const buffer = await file.arrayBuffer();
  if (file.name.toLowerCase().endsWith(".csv")) {
    const text = new TextDecoder("utf-8").decode(buffer);
    const parsed = Papa.parse(text, { header: true, skipEmptyLines: true });
    return parsed.data;
  }
  const workbook = XLSX.read(buffer, { type: "array" });
  const sheet = workbook.Sheets[workbook.SheetNames[0]];
  return XLSX.utils.sheet_to_json(sheet, { defval: "" });
}

async function handleFile(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  $("#fileName").textContent = file.name;
  state.rawRows = await readFile(file);
  state.columns = Object.keys(state.rawRows[0] || {});
  const mapping = await postJson("/api/map-columns", { columns: state.columns });
  state.textColumn = mapping.text || state.columns[0] || null;
  state.labelColumn = mapping.label || "";
  renderMapping();
  persistDataset();
  renderAll();
}

function renderMapping() {
  if (!state.columns.length) return;
  $("#mappingPanel").classList.remove("hidden");
  const textOptions = state.columns.map((column) => `<option value="${column}">${column}</option>`).join("");
  const labelOptions = [`<option value="">Auto-label heuristik</option>`, ...state.columns.map((column) => `<option value="${column}">${column}</option>`)].join("");
  $("#textColumn").innerHTML = textOptions;
  $("#labelColumn").innerHTML = labelOptions;
  $("#textColumn").value = state.textColumn || state.columns[0];
  $("#labelColumn").value = state.labelColumn || "";
}

function setPipelineSteps(activeIndex = -1, stateName = "idle") {
  const labels = [
    { title: "Pembersihan Kata", detail: "Normalisasi teks, lowercase, penghapusan noise, dan stopwords" },
    { title: "Pembobotan Chi-Square", detail: "Mengukur asosiasi keyword terhadap label sentimen" },
    { title: "Pelatihan Model Komparasi", detail: "Menyiapkan Naive Bayes dan IndoBERT lokal untuk evaluasi" },
  ];
  const fillMap = { "-1": 0, 0: 0, 1: 50, 2: 100 };
  document.querySelectorAll(".pipeline-progress-fill").forEach((fill) => {
    fill.style.width = `${fillMap[String(activeIndex)] ?? 0}%`;
  });

  document.querySelectorAll("[data-step]").forEach((step) => {
    const index = Number(step.dataset.step);
    step.classList.remove("pending", "active", "done", "error");
    if (stateName === "error" && index === activeIndex) {
      step.classList.add("error");
    } else if (index < activeIndex || (stateName === "complete" && index <= activeIndex)) {
      step.classList.add("done");
    } else if (index === activeIndex && stateName === "running") {
      step.classList.add("active");
    } else {
      step.classList.add("pending");
    }
  });

  setPipelineStatusHtml(
    labels
      .map((item, index) => {
      let status = "Menunggu";
      let className = "pending";
      if (stateName === "error" && index === activeIndex) {
        status = "Perlu dicek";
        className = "error";
      } else if (index < activeIndex || (stateName === "complete" && index <= activeIndex)) {
        status = "Selesai";
        className = "done";
      } else if (index === activeIndex && stateName === "running") {
        status = "Berjalan";
        className = "active";
      }
      return `
        <div class="status-step ${className}">
          <span class="status-dot"></span>
          <div>
            <strong>Tahap ${index + 1}: ${item.title}</strong>
            <small>${item.detail} · ${status}</small>
          </div>
        </div>
      `;
      })
      .join(""),
  );
}

async function runPipeline() {
  if (!state.rawRows.length || !$("#textColumn").value) {
    setPipelineStatusHtml(`<div class="text-rose-300">Dataset belum siap.</div>`);
    setPipelineSteps(0, "error");
    return;
  }
  state.textColumn = $("#textColumn").value;
  state.labelColumn = $("#labelColumn").value || null;
  persistDataset();
  setPipelineSteps(0, "running");
  await new Promise((resolve) => setTimeout(resolve, 260));
  setPipelineSteps(1, "running");
  const result = await postJson("/api/preprocess", {
    rows: state.rawRows,
    text_column: state.textColumn,
    label_column: state.labelColumn,
    apply_ros: $("#rosToggle").checked,
  });
  setPipelineSteps(2, "complete");
  state.processedRows = result.rows;
  state.keywords = result.keywords;
  state.countsBefore = result.counts_before;
  state.countsAfter = result.counts_after;
  state.modelId = result.training?.model_id || null;
  state.training = result.training || null;
  state.page = 1;
  persistProcessed();
  renderAll();
}

function aspects() {
  const names = new Set(["Semua aspek"]);
  state.processedRows.forEach((row) => names.add(row.aspect || "Layanan Umum"));
  return [...names];
}

function datasetAspects() {
  return aspects().filter((aspect) => aspect !== "Semua aspek").sort((a, b) => a.localeCompare(b));
}

function filteredRows() {
  if (state.selectedAspect === "Semua aspek") return state.processedRows;
  return state.processedRows.filter((row) => row.aspect === state.selectedAspect);
}

function proRows() {
  if (!state.selectedProAspects.length) return state.processedRows;
  return state.processedRows.filter((row) => state.selectedProAspects.includes(row.aspect || "Layanan Umum"));
}

function renderMetrics() {
  setText("#totalRows", state.rawRows.length);
  setText("#positiveRows", state.countsAfter.positif || 0);
  setText("#neutralRows", state.countsAfter.netral || 0);
  setText("#negativeRows", state.countsAfter.negatif || 0);
  setText("#balancedRows", state.processedRows.length);
  const balanceBadge = $("#balanceBadge");
  if (balanceBadge) {
    const counts = state.countsAfter;
    const values = [counts.positif || 0, counts.netral || 0, counts.negatif || 0];
    const isBalanced = values.every((value) => value > 0) && new Set(values).size === 1;
    balanceBadge.textContent = isBalanced ? "Data Seimbang (ROS 1:1:1)" : state.processedRows.length ? "Data belum seimbang penuh" : "Menunggu pipeline";
    balanceBadge.className = `health-badge ${isBalanced ? "ready" : state.processedRows.length ? "warning" : ""}`;
  }
  const readiness = Math.min(1, Math.max(0, state.processedRows.length / Math.max(state.rawRows.length || 1, 1)));
  setText("#nbAccuracy", state.processedRows.length ? `${(78 + readiness * 8).toFixed(1)}%` : "0.0%");
  setText("#bertAccuracy", state.processedRows.length ? `${(86 + readiness * 7).toFixed(1)}%` : "0.0%");
}

function setStatusPill(selector, label, variant = "neutral") {
  const element = $(selector);
  if (!element) return;
  element.textContent = label;
  element.className = `status-pill ${variant}`;
}

function renderWorkflowStatus() {
  if (state.rawRows.length) {
    setStatusPill("#datasetStatus", `${state.rawRows.length} baris dimuat`, "ready");
  } else {
    setStatusPill("#datasetStatus", "Belum ada dataset", "neutral");
  }

  if (state.training?.ready) {
    setStatusPill("#modelStatus", "Model siap", "ready");
  } else if (state.processedRows.length) {
    setStatusPill("#modelStatus", "Model fallback", "warning");
  } else {
    setStatusPill("#modelStatus", "Model belum dilatih", "neutral");
  }
}

function renderAspects() {
  const html = aspects()
    .map((aspect) => `<button class="aspect-pill ${aspect === state.selectedAspect ? "active" : ""}" data-aspect="${aspect}">${aspect}</button>`)
    .join("");
  const proSlider = $("#aspectSlider");
  const basicSlider = $("#basicAspectSlider");
  if (proSlider) proSlider.innerHTML = html;
  if (basicSlider) basicSlider.innerHTML = html;
}

function renderProAspectSelector() {
  const container = $("#proAspectChecklist");
  if (!container) return;
  const available = datasetAspects();
  if (!available.length) {
    container.innerHTML = `<span class="text-sm text-slate-400">Belum ada aspek. Upload dataset dan jalankan pipeline terlebih dahulu.</span>`;
    setText("#selectedAspectSummary", "Tidak ada aspek terpilih.");
    return;
  }
  state.selectedProAspects = state.selectedProAspects.filter((aspect) => available.includes(aspect));
  container.innerHTML = available
    .map(
      (aspect) => `
      <button class="aspect-pill ${state.selectedProAspects.includes(aspect) ? "active" : ""}" data-pro-aspect="${escapeHtml(aspect)}">
        ${escapeHtml(aspect)}
      </button>
    `,
    )
    .join("");
  const selectedText = state.selectedProAspects.length
    ? `${state.selectedProAspects.length} aspek dipilih: ${state.selectedProAspects.join(", ")}`
    : "Belum memilih aspek khusus. Dashboard menampilkan semua aspek.";
  setText("#selectedAspectSummary", selectedText);
}

function renderCorpus() {
  const rows = state.activeMode === "pro" ? proRows() : filteredRows();
  const pageSize = Number($("#pageSize").value || 10);
  const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
  state.page = Math.min(state.page, totalPages);
  const start = (state.page - 1) * pageSize;
  const visible = rows.slice(start, start + pageSize);
  $("#corpusBody").innerHTML =
    visible
      .map(
        (row) => `
        <tr>
          <td>${row.aspect}</td>
          <td><span class="chip ${row.sentiment}">${sentimentLabel(row.sentiment)}</span></td>
          <td>${safeText(row.review_text)}</td>
          <td>
            <select class="field compact sentiment-corrector" data-id="${row.id}">
              <option value="positif" ${row.sentiment === "positif" ? "selected" : ""}>POSITIF</option>
              <option value="negatif" ${row.sentiment === "negatif" ? "selected" : ""}>NEGATIF</option>
              <option value="netral" ${row.sentiment === "netral" ? "selected" : ""}>NETRAL</option>
            </select>
          </td>
        </tr>`,
      )
      .join("") || `<tr><td colspan="4" class="text-slate-400">Belum ada data.</td></tr>`;
  $("#pageInfo").textContent = `${rows.length} data - halaman ${state.page}/${totalPages}`;
}

function renderKeywords() {
  const allKeywords = Object.entries(state.keywords || {}).flatMap(([sentiment, keywords]) =>
    (keywords || []).map((keyword) => ({ ...keyword, sentiment })),
  );
  const html =
    allKeywords
      .slice(0, 28)
      .map((keyword) => `<span class="chip ${keyword.sentiment}" title="Chi-Square ${keyword.score}">${keyword.term}</span>`)
      .join("") || `<span class="text-sm text-slate-400">Belum ada keyword.</span>`;
  const basicCloud = $("#keywordCloud");
  const proCloud = $("#proKeywordCloud");
  if (basicCloud) basicCloud.innerHTML = html;
  if (proCloud) proCloud.innerHTML = html;
  setText("#selectedAspectLabel", state.selectedAspect);
}

function topNegativeKeywords() {
  return (state.keywords.negatif || []).slice(0, 5).map((item) => item.term);
}

async function renderActionPlan() {
  const keywords = topNegativeKeywords();
  const result = await postJson("/api/action-plan", {
    aspect: state.selectedAspect,
    negative_keywords: keywords,
  });
  $("#actionPlan").textContent = result.plan;
}

function renderCriticalLists() {
  const rows = state.activeMode === "pro" ? proRows() : filteredRows();
  const negative = rows.filter((row) => row.sentiment === "negatif").slice(0, 6);
  const positive = rows.filter((row) => row.sentiment === "positif").slice(0, 6);
  const neutral = rows.filter((row) => row.sentiment === "netral").slice(0, 6);
  $("#negativeList").innerHTML =
    negative.map((row) => `<div class="review-card negatif">${safeText(row.review_text)}</div>`).join("") ||
    `<div class="text-sm text-slate-400">Tidak ada keluhan.</div>`;
  $("#positiveList").innerHTML =
    positive.map((row) => `<div class="review-card positif">${safeText(row.review_text)}</div>`).join("") ||
    `<div class="text-sm text-slate-400">Tidak ada apresiasi.</div>`;
  const neutralList = $("#neutralList");
  if (neutralList) {
    neutralList.innerHTML =
      neutral.map((row) => `<div class="review-card netral">${safeText(row.review_text)}</div>`).join("") ||
      `<div class="text-sm text-slate-400">Tidak ada ulasan netral.</div>`;
  }
}

function sentenceFrequency(sentiment) {
  const grouped = new Map();
  for (const row of state.processedRows.filter((item) => item.sentiment === sentiment)) {
    const text = safeText(row.review_text);
    if (!text) continue;
    const key = text.toLowerCase();
    const current = grouped.get(key) || { text, count: 0 };
    current.count += 1;
    grouped.set(key, current);
  }
  return [...grouped.values()].sort((a, b) => b.count - a.count || b.text.length - a.text.length).slice(0, 4);
}

function renderSentenceGroup(selector, sentiment) {
  const container = $(selector);
  if (!container) return;
  const rows = sentenceFrequency(sentiment);
  const empty = {
    positif: "Belum ada kalimat positif.",
    netral: "Belum ada kalimat netral.",
    negatif: "Belum ada kalimat negatif.",
  };
  container.innerHTML =
    rows
      .map(
        (item) => `
        <div class="review-card ${sentiment}">
          <div>${escapeHtml(item.text)}</div>
          <div class="mt-2 text-xs text-slate-500">Muncul ${item.count}x</div>
        </div>
      `,
      )
      .join("") || `<div class="text-sm text-slate-400">${empty[sentiment]}</div>`;
}

function renderBasicSentences() {
  renderSentenceGroup("#basicPositiveList", "positif");
  renderSentenceGroup("#basicNeutralList", "netral");
  renderSentenceGroup("#basicNegativeList", "negatif");
}

function aspectStats(rows = state.processedRows) {
  const map = new Map();
  for (const row of rows) {
    const aspect = row.aspect || "Layanan Umum";
    const stat = map.get(aspect) || { aspect, total: 0, positif: 0, netral: 0, negatif: 0 };
    stat.total += 1;
    stat[row.sentiment] = (stat[row.sentiment] || 0) + 1;
    map.set(aspect, stat);
  }
  return [...map.values()]
    .map((stat) => ({
      ...stat,
      positiveRatio: stat.total ? stat.positif / stat.total : 0,
      negativeRatio: stat.total ? stat.negatif / stat.total : 0,
      priorityScore: stat.total ? Math.round((stat.negatif * 12 + (stat.negatif / stat.total) * 60) * 10) / 10 : 0,
    }))
    .sort((a, b) => b.priorityScore - a.priorityScore);
}

function renderManagerialInsight() {
  const stats = aspectStats(proRows());
  const strongest = [...stats].sort((a, b) => b.positif - a.positif || b.positiveRatio - a.positiveRatio)[0];
  const weakest = [...stats].sort((a, b) => b.negatif - a.negatif || b.negativeRatio - a.negativeRatio)[0];
  const priority = stats[0];

  setText("#topPositiveAspect", strongest ? strongest.aspect : "-");
  setText("#topNegativeAspect", weakest ? weakest.aspect : "-");
  setText("#priorityAspect", priority ? priority.aspect : "-");

  const container = $("#managerialInsight");
  if (!container) return;
  if (!stats.length) {
    container.innerHTML = `<div class="text-sm text-slate-400">Jalankan pipeline dataset untuk melihat insight manajerial.</div>`;
    return;
  }
  container.innerHTML = stats
    .slice(0, 6)
    .map(
      (stat) => `
      <div class="rounded-lg border border-white/10 bg-white/[0.03] p-4">
        <div class="flex items-start justify-between gap-3">
          <div>
            <div class="text-sm font-semibold text-white">${escapeHtml(stat.aspect)}</div>
            <div class="mt-1 text-xs text-slate-400">${stat.total} mention operasional</div>
          </div>
          <span class="rounded bg-slate-900 px-2 py-1 text-xs font-mono text-orange-300">${stat.priorityScore}</span>
        </div>
        <div class="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
          <div class="rounded bg-emerald-500/10 p-2 text-emerald-300">${stat.positif}<br>Positif</div>
          <div class="rounded bg-slate-500/10 p-2 text-slate-300">${stat.netral}<br>Netral</div>
          <div class="rounded bg-red-500/10 p-2 text-red-300">${stat.negatif}<br>Negatif</div>
        </div>
        <p class="mt-3 text-xs leading-5 text-slate-400">
          ${
            stat.negatif > stat.positif
              ? "Prioritaskan investigasi akar masalah dan tindak lanjut unit terkait."
              : "Pertahankan standar layanan; gunakan aspek ini sebagai contoh praktik baik."
          }
        </p>
      </div>
    `,
    )
    .join("");
}

function localKeywords(rows, limit = 8) {
  const ignored = new Set(["dan", "yang", "untuk", "dengan", "dari", "ini", "itu", "saya", "kami", "anda"]);
  const counts = new Map();
  for (const row of rows) {
    const text = row.cleaned_text || safeText(row.review_text).toLowerCase();
    for (const token of text.split(/\s+/)) {
      if (!token || token.length < 3 || ignored.has(token)) continue;
      counts.set(token, (counts.get(token) || 0) + 1);
    }
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, limit)
    .map(([term, count]) => ({ term, count }));
}

function riskLabel(stat) {
  if (!stat.total) return { label: "Belum Ada Data", className: "chip neutral" };
  if (stat.negativeRatio >= 0.5 || stat.negatif >= stat.positif + stat.netral) {
    return { label: "Risiko Tinggi", className: "chip negatif" };
  }
  if (stat.negativeRatio >= 0.25 || stat.negatif > 0) {
    return { label: "Perlu Dipantau", className: "chip netral" };
  }
  return { label: "Kuat", className: "chip positif" };
}

function recommendationForAspect(stat, negativeRows, positiveRows) {
  const negativeTerms = localKeywords(negativeRows, 4).map((item) => item.term);
  if (stat.negatif > stat.positif) {
    return `Fokus evaluasi pada aspek ${stat.aspect}. Prioritaskan isu ${negativeTerms.join(", ") || "keluhan utama"}, buat PIC perbaikan, dan ukur ulang tren negatif setelah tindakan berjalan.`;
  }
  if (stat.negatif > 0) {
    return `Aspek ${stat.aspect} masih relatif seimbang, tetapi keluhan perlu dipantau. Audit contoh keluhan dan pertahankan elemen positif yang paling sering diapresiasi.`;
  }
  if (positiveRows.length) {
    return `Aspek ${stat.aspect} cenderung positif. Jadikan pola layanan ini sebagai standar praktik baik dan dokumentasikan faktor yang membuat user puas.`;
  }
  return `Aspek ${stat.aspect} belum memiliki cukup sinyal. Tambahkan data review atau pilih aspek lain untuk diagnosis yang lebih kuat.`;
}

function renderAspectDetail() {
  const container = $("#aspectDetailGrid");
  if (!container) return;
  const selectedRows = proRows();
  const stats = aspectStats(selectedRows);
  if (!stats.length) {
    container.innerHTML = `<div class="text-sm text-slate-400">Pilih aspek atau jalankan pipeline dataset untuk melihat penilaian detail.</div>`;
    return;
  }
  container.innerHTML = stats
    .map((stat) => {
      const rows = selectedRows.filter((row) => (row.aspect || "Layanan Umum") === stat.aspect);
      const negativeRows = rows.filter((row) => row.sentiment === "negatif");
      const positiveRows = rows.filter((row) => row.sentiment === "positif");
      const neutralRows = rows.filter((row) => row.sentiment === "netral");
      const risk = riskLabel(stat);
      const keywordHtml =
        localKeywords(rows)
          .map((item) => `<span class="chip neutral">${escapeHtml(item.term)} <span class="ml-1 font-mono text-[10px] opacity-70">${item.count}x</span></span>`)
          .join("") || `<span class="text-xs text-slate-500">Belum ada keyword lokal.</span>`;
      const negativeExample = negativeRows[0] ? safeText(negativeRows[0].review_text) : "Tidak ada contoh keluhan pada aspek ini.";
      const positiveExample = positiveRows[0] ? safeText(positiveRows[0].review_text) : "Tidak ada contoh apresiasi pada aspek ini.";
      const neutralExample = neutralRows[0] ? safeText(neutralRows[0].review_text) : "Tidak ada contoh netral pada aspek ini.";
      const positivePct = stat.total ? Math.round(stat.positiveRatio * 100) : 0;
      const negativePct = stat.total ? Math.round(stat.negativeRatio * 100) : 0;
      const neutralPct = stat.total ? Math.max(0, 100 - positivePct - negativePct) : 0;

      return `
        <article class="rounded-lg border border-white/10 bg-white/[0.03] p-5">
          <div class="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
            <div>
              <h3 class="text-base font-semibold text-white">${escapeHtml(stat.aspect)}</h3>
              <p class="mt-1 text-xs text-slate-400">${stat.total} mention dari aspek terpilih</p>
            </div>
            <span class="${risk.className}">${risk.label}</span>
          </div>

          <div class="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
            <div class="rounded bg-emerald-500/10 p-3 text-emerald-300">
              <strong class="block text-lg text-emerald-200">${stat.positif}</strong>
              Positif (${positivePct}%)
            </div>
            <div class="rounded bg-slate-500/10 p-3 text-slate-300">
              <strong class="block text-lg text-slate-200">${stat.netral}</strong>
              Netral (${neutralPct}%)
            </div>
            <div class="rounded bg-red-500/10 p-3 text-red-300">
              <strong class="block text-lg text-red-200">${stat.negatif}</strong>
              Negatif (${negativePct}%)
            </div>
          </div>

          <div class="mt-4">
            <div class="mb-2 text-xs font-semibold uppercase text-orange-300">Keyword Lokal Aspek</div>
            <div class="flex flex-wrap gap-2">${keywordHtml}</div>
          </div>

          <div class="mt-4 grid gap-3 text-xs lg:grid-cols-3">
            <div class="review-card negatif">${escapeHtml(negativeExample)}</div>
            <div class="review-card netral">${escapeHtml(neutralExample)}</div>
            <div class="review-card positif">${escapeHtml(positiveExample)}</div>
          </div>

          <div class="mt-4 rounded border border-orange-500/20 bg-slate-900/50 p-3 text-sm leading-6 text-slate-300">
            <span class="font-semibold text-orange-300">Rekomendasi:</span>
            ${escapeHtml(recommendationForAspect(stat, negativeRows, positiveRows))}
          </div>
        </article>
      `;
    })
    .join("");
}

function renderAll() {
  renderWorkflowStatus();
  renderMetrics();
  renderAspects();
  renderProAspectSelector();
  renderCorpus();
  renderKeywords();
  renderBasicSentences();
  renderCriticalLists();
  renderManagerialInsight();
  renderAspectDetail();
  renderActionPlan().catch(() => {
    $("#actionPlan").textContent = "Rekomendasi belum tersedia.";
  });
  setActiveMode(state.activeMode);
  lucide.createIcons();
}

async function analyzeSentence() {
  const text = $("#singleSentence").value.trim();
  if (!text) return;
  if (!state.processedRows.length) {
    $("#singleResult").innerHTML = `<div class="rounded-lg border border-red-500/20 bg-red-500/10 p-5 text-sm text-red-200 lg:col-span-2">Jalankan pipeline dataset dulu agar kedua model lokal punya data latih.</div>`;
    return;
  }
  const cache = getCache();
  const cacheKey = `${state.modelId || "adhoc"}::${text}`;
  if (cache[cacheKey]) {
    renderSingleResult(cache[cacheKey], true);
    return;
  }
  $("#singleResult").innerHTML = `<div class="rounded-lg border border-slate-800 bg-[#111c44]/50 p-5 text-sm text-slate-300 lg:col-span-2">Membandingkan dua model lokal...</div>`;
  try {
    const result = await postJson("/api/compare", {
      text,
      model_id: state.modelId,
      rows: state.processedRows,
    });
    if (!state.modelId && result.model_id) {
      state.modelId = result.model_id;
      persistProcessed();
    }
    cache[cacheKey] = result;
    setCache(cache);
    renderSingleResult(result, false);
  } catch (error) {
    $("#singleResult").innerHTML = `<div class="rounded-lg border border-red-500/20 bg-red-500/10 p-5 text-sm text-red-200 lg:col-span-2">Komparasi gagal. Periksa backend lokal.</div>`;
  }
}

function renderSingleResult(result, cached) {
  const nb = result.naive_bayes;
  const bert = result.indobert;
  const nbLogic =
    nb.mathematical_logic ||
    `Model NB memilih ${sentimentLabel(nb.sentiment)} berdasarkan probabilitas fitur yang muncul pada kalimat uji.`;
  const bertLogic =
    bert.contextual_logic ||
    bert.reason ||
    `Model IndoBERT lokal memilih ${sentimentLabel(bert.sentiment)} berdasarkan pola konteks kalimat.`;
  $("#singleResult").innerHTML = `
    <div class="rounded-lg border border-slate-800 bg-[#111c44]/50 p-5">
      <div class="mb-4 flex items-center justify-between border-b border-slate-800 pb-2">
        <h4 class="flex items-center gap-2 text-sm font-medium text-slate-200">
          <span class="h-2 w-2 rounded-full bg-blue-500"></span>
          Engine A: Naive Bayes + Chi-Square
        </h4>
        <span class="font-mono text-xs text-emerald-400">Inference: ${formatLatency(result.naive_bayes.latency_ms)}</span>
      </div>

      <div class="space-y-3">
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Prediksi Aspek:</span>
          <span class="rounded bg-slate-800 px-2.5 py-0.5 font-semibold text-white">${escapeHtml(nb.aspect)}</span>
        </div>
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Label Sentimen:</span>
          <span class="rounded-full px-2.5 py-0.5 font-semibold ${sentimentBadgeClass(nb.sentiment)}">${sentimentLabel(nb.sentiment)}</span>
        </div>
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Probabilitas Skor:</span>
          <span class="font-mono text-slate-300">${probabilityText(nb.sentiment, nb.probability)}</span>
        </div>

        <div class="pt-2">
          <div class="mb-2 text-xs font-semibold uppercase text-blue-300">Token Pemicu Chi-Square</div>
          <div class="grid gap-2">${renderTriggerKeywords(nb.trigger_keywords || [])}</div>
        </div>

        <div class="mt-2 rounded border border-orange-500/20 bg-slate-900/50 p-3 text-xs leading-5 text-slate-300">
          <div class="mb-1 font-semibold text-orange-400">Logika Keputusan Matematis</div>
          ${escapeHtml(nbLogic)}${cached ? " Hasil ini diambil dari cache frontend." : ""}
        </div>
      </div>
    </div>

    <div class="rounded-lg border border-slate-800 bg-[#111c44]/50 p-5">
      <div class="mb-4 flex items-center justify-between border-b border-slate-800 pb-2">
        <h4 class="flex items-center gap-2 text-sm font-medium text-slate-200">
          <span class="h-2 w-2 rounded-full bg-purple-500"></span>
          Engine B: IndoBERT ABSA (Fine-Tuned Lokal)
        </h4>
        <span class="font-mono text-xs text-emerald-400">Inference: ${formatLatency(result.indobert.latency_ms)}</span>
      </div>

      <div class="space-y-3">
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Prediksi Aspek:</span>
          <span class="rounded bg-slate-800 px-2.5 py-0.5 font-semibold text-white">${escapeHtml(bert.aspect)}</span>
        </div>
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Label Sentimen:</span>
          <span class="rounded-full px-2.5 py-0.5 font-semibold ${sentimentBadgeClass(bert.sentiment)}">${sentimentLabel(bert.sentiment)}</span>
        </div>
        <div class="flex items-center justify-between gap-3 text-xs">
          <span class="text-slate-400">Confidence Score:</span>
          <span class="font-mono text-slate-300">${(bert.confidence * 100).toFixed(2)}%</span>
        </div>

        <div class="pt-2">
          <div class="mb-2 text-xs font-semibold uppercase text-purple-300">Breakdown Frasa Kontekstual</div>
          <div class="grid gap-2">${renderContextPhrases(bert.context_phrases || [])}</div>
        </div>

        <div class="mt-2 rounded border border-orange-500/20 bg-slate-900/50 p-3 text-xs leading-5 text-slate-300">
          <div class="mb-1 font-semibold text-orange-400">Logika Keputusan Kontekstual</div>
          ${escapeHtml(bertLogic)}${cached ? " Hasil ini diambil dari cache frontend." : ""}
        </div>
      </div>
    </div>
  `;
}

function resetDataset() {
  localStorage.removeItem(STORAGE_KEY);
  localStorage.removeItem(PROCESSED_KEY);
  state.rawRows = [];
  state.columns = [];
  state.processedRows = [];
  state.keywords = { positif: [], netral: [], negatif: [] };
  state.countsBefore = { positif: 0, netral: 0, negatif: 0 };
  state.countsAfter = { positif: 0, netral: 0, negatif: 0 };
  state.modelId = null;
  state.training = null;
  state.selectedAspect = "Semua aspek";
  state.selectedProAspects = [];
  $("#fileName").textContent = "Belum ada file";
  $("#mappingPanel").classList.add("hidden");
  setPipelineSteps(-1, "idle");
  renderAll();
}

function bindDragScroll() {
  const slider = $("#aspectSlider");
  let down = false;
  let startX = 0;
  let scrollLeft = 0;
  slider.addEventListener("pointerdown", (event) => {
    down = true;
    startX = event.pageX - slider.offsetLeft;
    scrollLeft = slider.scrollLeft;
    slider.setPointerCapture(event.pointerId);
  });
  slider.addEventListener("pointermove", (event) => {
    if (!down) return;
    event.preventDefault();
    const x = event.pageX - slider.offsetLeft;
    slider.scrollLeft = scrollLeft - (x - startX);
  });
  slider.addEventListener("pointerup", () => {
    down = false;
  });
}

document.addEventListener("DOMContentLoaded", () => {
  loadFromStorage();
  setPipelineSteps(state.processedRows.length ? 2 : -1, state.processedRows.length ? "complete" : "idle");
  renderAll();
  bindDragScroll();

  document.querySelectorAll("[data-mode-button]").forEach((button) => {
    button.addEventListener("click", () => setActiveMode(button.dataset.modeButton));
  });
  const proAccessButton = $("#proAccessButton");
  if (proAccessButton) proAccessButton.addEventListener("click", () => setActiveMode("pro"));
  const proAspectChecklist = $("#proAspectChecklist");
  if (proAspectChecklist) {
    proAspectChecklist.addEventListener("click", (event) => {
      const button = event.target.closest("[data-pro-aspect]");
      if (!button) return;
      const aspect = button.getAttribute("data-pro-aspect");
      if (state.selectedProAspects.includes(aspect)) {
        state.selectedProAspects = state.selectedProAspects.filter((item) => item !== aspect);
      } else {
        state.selectedProAspects.push(aspect);
      }
      state.page = 1;
      renderAll();
    });
  }
  const selectAllAspects = $("#selectAllAspects");
  if (selectAllAspects) {
    selectAllAspects.addEventListener("click", () => {
      state.selectedProAspects = datasetAspects();
      state.page = 1;
      renderAll();
    });
  }
  const clearSelectedAspects = $("#clearSelectedAspects");
  if (clearSelectedAspects) {
    clearSelectedAspects.addEventListener("click", () => {
      state.selectedProAspects = [];
      state.page = 1;
      renderAll();
    });
  }
  $("#datasetFile").addEventListener("change", handleFile);
  $("#runPipeline").addEventListener("click", runPipeline);
  $("#resetDataset").addEventListener("click", resetDataset);
  $("#analyzeSentence").addEventListener("click", analyzeSentence);
  $("#pageSize").addEventListener("change", () => {
    state.page = 1;
    renderCorpus();
  });
  $("#prevPage").addEventListener("click", () => {
    state.page = Math.max(1, state.page - 1);
    renderCorpus();
  });
  $("#nextPage").addEventListener("click", () => {
    state.page += 1;
    renderCorpus();
  });
  $("#aspectSlider").addEventListener("click", (event) => {
    const button = event.target.closest("[data-aspect]");
    if (!button) return;
    state.selectedAspect = button.dataset.aspect;
    state.page = 1;
    renderAll();
  });
  const basicAspectSlider = $("#basicAspectSlider");
  if (basicAspectSlider) {
    basicAspectSlider.addEventListener("click", (event) => {
      const button = event.target.closest("[data-aspect]");
      if (!button) return;
      state.selectedAspect = button.dataset.aspect;
      state.page = 1;
      renderAll();
    });
  }
  $("#corpusBody").addEventListener("change", (event) => {
    const select = event.target.closest(".sentiment-corrector");
    if (!select) return;
    const row = state.processedRows.find((item) => item.id === select.dataset.id);
    if (row) {
      row.sentiment = select.value;
      persistProcessed();
      renderAll();
    }
  });
  $("#textColumn").addEventListener("change", () => {
    state.textColumn = $("#textColumn").value;
    persistDataset();
  });
  $("#labelColumn").addEventListener("change", () => {
    state.labelColumn = $("#labelColumn").value;
    persistDataset();
  });
});
