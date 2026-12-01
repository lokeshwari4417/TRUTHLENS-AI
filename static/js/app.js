/**
 * TruthLens AI – Main Frontend Application Controller
 */

(() => {
  const MIN_CHARS = 30;
  const MIN_WORDS = 5;
  const MAX_CHARS = 25000;

  const PAGE_META = {
    overview: {
      title: "Overview",
      subtitle: "System telemetry, recent predictions, and NLP pipeline summary",
    },
    analyze: {
      title: "Analyze News",
      subtitle: "Run TF-IDF and Logistic Regression classification on headlines or articles",
    },
    history: {
      title: "Analysis History",
      subtitle: "Search, filter, inspect, and export past local predictions",
    },
    samples: {
      title: "Sample News",
      subtitle: "Educational news examples tested live against the trained model",
    },
    model: {
      title: "Model Insights",
      subtitle: "Training dataset details, evaluation metrics, and classifier mechanics",
    },
    about: {
      title: "About Project",
      subtitle: "Architecture, methodology, limitations, and academic scope",
    },
  };

  // Educational sample texts (predictions are ALWAYS computed live by the backend ML model)
  const EDUCATIONAL_SAMPLES = [
    {
      id: "sample-real-economy",
      category: "Example Real News",
      badgeClass: "real",
      headline: "Federal Reserve Holds Benchmark Interest Rate Steady Amid Cooling Inflation Data",
      text:
        "Policymakers at the central bank voted unanimously on Wednesday to keep the benchmark lending rate unchanged within the current target range, citing steady progress toward their two percent inflation objective. According to the official policy statement released following the two-day meeting, consumer price growth has moderated over the past two quarters while labor market conditions remain resilient. Economists surveyed ahead of the announcement broadly expected the pause, noting that officials are awaiting additional quarterly employment and manufacturing reports before considering future adjustments.",
    },
    {
      id: "sample-real-science",
      category: "Example Real News",
      badgeClass: "real",
      headline: "European Space Agency Confirms Launch Window for Next-Generation Climate Satellite",
      text:
        "Scientists and mission engineers announced on Thursday that final thermal vacuum testing has concluded for a new Earth observation satellite designed to track coastal sea-level changes and atmospheric methane concentrations. Data from the mission will be shared openly with climate researchers and meteorological agencies worldwide once calibration passes its initial ninety-day orbit check. Project directors stated in a briefing that international partner universities contributed key spectrometer components over a four-year development cycle.",
    },
    {
      id: "sample-fake-conspiracy",
      category: "Example Fake News",
      badgeClass: "fake",
      headline: "SHOCKING BOMBSHELL: Secret Underground Network Exposed as Officials Panic Over Leaked Files!",
      text:
        "BREAKING ALERT!! Mainstream media won't tell you what anonymous insiders just leaked about a secret global plan to shut down the entire power grid next Tuesday! Everyone knows this 100% proven cover-up has been hidden for years, and officials are completely terrified that the truth is finally coming out! Share before this is deleted soon!! Wake up people, act now and spread the word before it's too late — this outrageous betrayal proves everything was totally rigged from the start!!",
    },
    {
      id: "sample-sensational-headline",
      category: "Example Sensational Headline",
      badgeClass: "sensational",
      headline: "UNBELIEVABLE Miracle Breakthrough? Scientists Stunned by Bizarre New Diet Trick!",
      text:
        "You won't believe what researchers allegedly stumbled upon while testing an ordinary kitchen ingredient that critics say could shake up the entire wellness industry overnight! Although no peer-reviewed clinical trial has been published yet and university spokespersons declined immediate comment, online commentators are already calling the preliminary lab observation a mind-blowing game changer.",
    },
  ];

  let currentResult = null;
  let modalRecord = null;
  let confirmCallback = null;
  let isAnalyzing = false;

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDateTime(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function refreshIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
      window.lucide.createIcons();
    }
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    const iconName =
      type === "success" ? "check-circle-2" : type === "error" ? "alert-circle" : type === "warning" ? "alert-triangle" : "info";

    toast.innerHTML = `<i data-lucide="${iconName}"></i><span>${escapeHtml(message)}</span>`;
    container.appendChild(toast);
    refreshIcons();

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateY(6px)";
      toast.style.transition = "all 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, 3400);
  }

  function animateCounter(el, target) {
    if (!el) return;
    const end = Number(target) || 0;
    const start = Number(el.dataset.currentValue || 0);
    if (start === end) {
      el.textContent = String(end);
      return;
    }
    el.dataset.currentValue = String(end);
    const duration = 380;
    const startTime = performance.now();

    function step(now) {
      const progress = Math.min((now - startTime) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const val = Math.round(start + (end - start) * eased);
      el.textContent = String(val);
      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        el.textContent = String(end);
      }
    }
    requestAnimationFrame(step);
  }

  // ---------------------------------------------------------------------------
  // Navigation & Mobile Drawer
  // ---------------------------------------------------------------------------

  function navigateTo(pageKey) {
    const validKey = PAGE_META[pageKey] ? pageKey : "overview";

    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${validKey}`);
    });

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === validKey);
    });

    const meta = PAGE_META[validKey];
    document.getElementById("pageTitle").textContent = meta.title;
    document.getElementById("pageSubtitle").textContent = meta.subtitle;

    if (window.location.hash !== `#${validKey}`) {
      window.history.replaceState(null, "", `#${validKey}`);
    }

    closeMobileSidebar();

    if (validKey === "overview") {
      renderOverview();
    } else if (validKey === "history") {
      renderHistoryList();
    }
  }

  function openMobileSidebar() {
    document.getElementById("sidebar").classList.add("open");
    document.getElementById("sidebarBackdrop").classList.add("visible");
  }

  function closeMobileSidebar() {
    document.getElementById("sidebar").classList.remove("open");
    document.getElementById("sidebarBackdrop").classList.remove("visible");
  }

  // ---------------------------------------------------------------------------
  // Backend Health & Model Metadata
  // ---------------------------------------------------------------------------

  async function loadHealthAndModelInfo() {
    const statusPill = document.getElementById("modelStatusPill");
    const statusText = document.getElementById("modelStatusText");
    const alertBanner = document.getElementById("modelAlertBanner");
    const alertMsg = document.getElementById("modelAlertMessage");

    try {
      const healthResp = await fetch("/api/health");
      const health = await healthResp.json();

      if (health.model_available) {
        statusPill.className = "status-pill status-ready";
        statusText.textContent = "ML Model Ready";
        alertBanner.classList.add("hidden");
      } else {
        statusPill.className = "status-pill status-error";
        statusText.textContent = "Model Not Trained";
        alertMsg.textContent = health.message || "Run python ml/train_model.py to train the model.";
        alertBanner.classList.remove("hidden");
        return;
      }

      const infoResp = await fetch("/api/model-info");
      if (!infoResp.ok) return;
      const payload = await infoResp.json();
      if (payload.status === "success" && payload.model) {
        renderModelInsights(payload.model);
      }
    } catch (_err) {
      statusPill.className = "status-pill status-error";
      statusText.textContent = "Backend Unreachable";
    }
  }

  function renderModelInsights(model) {
    const metrics = model.metrics || {};
    const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "--");

    document.getElementById("topbarAccuracyValue").textContent = pct(metrics.accuracy);

    // Overview Summary Card
    document.getElementById("ovAccuracy").textContent = pct(metrics.accuracy);
    document.getElementById("ovPrecision").textContent = pct(metrics.precision);
    document.getElementById("ovRecall").textContent = pct(metrics.recall);
    document.getElementById("ovF1").textContent = pct(metrics.f1_score);
    document.getElementById("ovAlgorithm").textContent = model.algorithm || "TF-IDF + Logistic Regression";
    document.getElementById("overviewModelDataset").textContent = model.dataset_name || "Evaluated on held-out test split";
    document.getElementById("ovRecords").textContent =
      model.training_records && model.testing_records
        ? `${model.training_records.toLocaleString()} train / ${model.testing_records.toLocaleString()} test`
        : "--";

    // Model Insights Page
    document.getElementById("miAccuracy").textContent = pct(metrics.accuracy);
    document.getElementById("miPrecision").textContent = pct(metrics.precision);
    document.getElementById("miRecall").textContent = pct(metrics.recall);
    document.getElementById("miF1").textContent = pct(metrics.f1_score);

    document.getElementById("miName").textContent = model.model_name || "--";
    document.getElementById("miAlgorithm").textContent = model.algorithm || "--";
    document.getElementById("miFeatures").textContent = model.feature_extraction || "--";
    document.getElementById("miDataset").textContent = model.dataset_name || "--";
    document.getElementById("miDate").textContent = formatDateTime(model.training_date);
    document.getElementById("miTrainCount").textContent =
      typeof model.training_records === "number" ? model.training_records.toLocaleString() : "--";
    document.getElementById("miTestCount").textContent =
      typeof model.testing_records === "number" ? model.testing_records.toLocaleString() : "--";
    document.getElementById("miVocabSize").textContent =
      typeof model.vocabulary_size === "number" ? `${model.vocabulary_size.toLocaleString()} n-grams` : "--";

    // Confusion Matrix
    const cm = metrics.confusion_matrix;
    const cmBox = document.getElementById("confusionMatrixContainer");
    if (cm && typeof cm.true_fake === "number") {
      cmBox.innerHTML = `
        <div class="cm-grid">
          <div></div>
          <div class="cm-head">Predicted FAKE</div>
          <div class="cm-head">Predicted REAL</div>

          <div class="cm-row-label">Actual FAKE</div>
          <div class="cm-cell tp">
            <strong>${cm.true_fake.toLocaleString()}</strong>
            <span>True Fake (TN)</span>
          </div>
          <div class="cm-cell err">
            <strong>${cm.false_real.toLocaleString()}</strong>
            <span>False Real (FP)</span>
          </div>

          <div class="cm-row-label">Actual REAL</div>
          <div class="cm-cell err">
            <strong>${cm.false_fake.toLocaleString()}</strong>
            <span>False Fake (FN)</span>
          </div>
          <div class="cm-cell tp">
            <strong>${cm.true_real.toLocaleString()}</strong>
            <span>True Real (TP)</span>
          </div>
        </div>
      `;
    }

    // Per-Class Metrics Chart
    window.TruthLensCharts.updateModelMetricsChart(metrics);

    // Top Global Features
    const topFeatures = model.top_features || {};
    renderTokenChips("globalRealTerms", topFeatures.real_indicators || [], "real", "weight");
    renderTokenChips("globalFakeTerms", topFeatures.fake_indicators || [], "fake", "weight");
  }

  function renderTokenChips(containerId, items, tone, scoreField) {
    const container = document.getElementById(containerId);
    if (!container) return;
    if (!items || items.length === 0) {
      container.innerHTML = `<span class="hint-text">No strong terms detected in vocabulary match.</span>`;
      return;
    }
    container.innerHTML = items
      .map(
        (item) =>
          `<span class="token-chip ${tone}">${escapeHtml(item.term)} <strong>(${Number(item[scoreField] || 0).toFixed(2)})</strong></span>`
      )
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Overview Rendering
  // ---------------------------------------------------------------------------

  function renderOverview() {
    const records = window.TruthLensHistory.loadAll();
    const stats = window.TruthLensHistory.getStats();

    document.getElementById("historyCountBadge").textContent = String(stats.total);

    animateCounter(document.getElementById("kpiTotal"), stats.total);
    animateCounter(document.getElementById("kpiReal"), stats.real);
    animateCounter(document.getElementById("kpiFake"), stats.fake);
    animateCounter(document.getElementById("kpiLowConf"), stats.lowConf);

    const realPct = stats.total > 0 ? ((stats.real / stats.total) * 100).toFixed(1) : "0";
    const fakePct = stats.total > 0 ? ((stats.fake / stats.total) * 100).toFixed(1) : "0";
    document.getElementById("kpiRealPct").textContent = `${realPct}% of total analyses`;
    document.getElementById("kpiFakePct").textContent = `${fakePct}% of total analyses`;

    window.TruthLensCharts.updateDistributionChart(records);
    window.TruthLensCharts.updateActivityChart(records);

    const recentBox = document.getElementById("recentActivityContainer");
    const recent = records.slice(0, 5);
    if (recent.length === 0) {
      recentBox.innerHTML = `
        <div class="empty-state compact">
          <i data-lucide="inbox"></i>
          <p>No recent analyses</p>
          <span>Your recent predictions will appear here for quick review.</span>
        </div>
      `;
    } else {
      recentBox.innerHTML = `<div class="recent-list">${recent
        .map((r) => {
          const badgeClass = r.is_low_confidence ? "low" : r.prediction_code === "REAL" ? "real" : "fake";
          const badgeLabel = r.is_low_confidence ? `${r.prediction} (Low Conf)` : r.prediction;
          return `
            <div class="recent-item" data-inspect-id="${escapeHtml(r.analysis_id)}">
              <div class="recent-item-text">
                <div class="recent-item-title">${escapeHtml(r.preview || "Untitled analysis")}</div>
                <div class="recent-item-date">${escapeHtml(formatDateTime(r.timestamp))} • ${Number(r.confidence).toFixed(1)}% confidence</div>
              </div>
              <span class="pill-badge ${badgeClass}">${escapeHtml(badgeLabel)}</span>
            </div>
          `;
        })
        .join("")}</div>`;

      recentBox.querySelectorAll("[data-inspect-id]").forEach((el) => {
        el.addEventListener("click", () => openDetailModal(el.dataset.inspectId));
      });
    }

    refreshIcons();
  }

  // ---------------------------------------------------------------------------
  // Analyze News Workflow
  // ---------------------------------------------------------------------------

  function updateInputCounters() {
    const headline = document.getElementById("headlineInput").value || "";
    const article = document.getElementById("articleInput").value || "";
    const combined = [headline.trim(), article.trim()].filter(Boolean).join(" ");

    const charCount = article.length;
    const words = combined ? combined.trim().split(/\s+/).filter(Boolean).length : 0;

    document.getElementById("charCount").textContent = charCount.toLocaleString();
    document.getElementById("wordCount").textContent = words.toLocaleString();

    const pill = document.getElementById("lengthStatus");
    const combinedLen = combined.length;

    if (combinedLen === 0) {
      pill.className = "length-pill neutral";
      pill.textContent = "Waiting for text";
    } else if (combinedLen < MIN_CHARS || words < MIN_WORDS) {
      pill.className = "length-pill warn";
      pill.textContent = `Need at least ${MIN_CHARS} chars & ${MIN_WORDS} words`;
    } else if (combinedLen > MAX_CHARS) {
      pill.className = "length-pill warn";
      pill.textContent = `Exceeds ${MAX_CHARS.toLocaleString()} char limit`;
    } else {
      pill.className = "length-pill ok";
      pill.textContent = "Ready to analyze";
    }
  }

  function showAnalyzeError(message) {
    const box = document.getElementById("analyzeErrorBox");
    const txt = document.getElementById("analyzeErrorText");
    txt.textContent = message;
    box.classList.remove("hidden");
  }

  function clearAnalyzeError() {
    document.getElementById("analyzeErrorBox").classList.add("hidden");
  }

  async function submitAnalysis(e) {
    if (e) e.preventDefault();
    if (isAnalyzing) return;
    clearAnalyzeError();

    const headline = document.getElementById("headlineInput").value.trim();
    const article = document.getElementById("articleInput").value.trim();
    const combined = [headline, article].filter(Boolean).join("\n\n");
    const words = combined ? combined.split(/\s+/).filter(Boolean).length : 0;

    if (!combined) {
      showAnalyzeError("Please enter a news headline or article body before submitting.");
      return;
    }
    if (combined.length < MIN_CHARS || words < MIN_WORDS) {
      showAnalyzeError(
        `Input is too short (${combined.length} chars, ${words} words). Provide at least ${MIN_CHARS} characters and ${MIN_WORDS} words.`
      );
      return;
    }
    if (combined.length > MAX_CHARS) {
      showAnalyzeError(`Submitted text exceeds the ${MAX_CHARS.toLocaleString()} character limit.`);
      return;
    }

    const submitBtn = document.getElementById("analyzeSubmitBtn");
    const loadingBox = document.getElementById("analyzeLoadingBox");
    const resultPanel = document.getElementById("analysisResultPanel");

    isAnalyzing = true;
    submitBtn.disabled = true;
    loadingBox.classList.remove("hidden");

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ headline, text: article }),
      });

      const data = await response.json().catch(() => null);

      if (!response.ok || !data || data.status !== "success") {
        resultPanel.classList.add("hidden");
        const errMsg =
          (data && data.message) || `Analysis request failed (HTTP ${response.status}).`;
        showAnalyzeError(errMsg);
        showToast(errMsg, "error");
        return;
      }

      currentResult = data;
      window.TruthLensHistory.addRecord(data);
      renderAnalysisResult(data);
      renderOverview();
      showToast("News analysis completed successfully.", "success");
    } catch (_err) {
      resultPanel.classList.add("hidden");
      const netMsg = "Network error: Could not reach the TruthLens Flask server.";
      showAnalyzeError(netMsg);
      showToast(netMsg, "error");
    } finally {
      isAnalyzing = false;
      submitBtn.disabled = false;
      loadingBox.classList.add("hidden");
    }
  }

  function renderAnalysisResult(res) {
    const panel = document.getElementById("analysisResultPanel");
    const card = document.getElementById("verdictCard");
    const badge = document.getElementById("verdictBadge");
    const lowBadge = document.getElementById("lowConfBadge");

    card.classList.remove("verdict-real", "verdict-fake", "verdict-low");
    badge.classList.remove("real", "fake");

    if (res.is_low_confidence) {
      card.classList.add("verdict-low");
      lowBadge.classList.remove("hidden");
    } else if (res.prediction_code === "REAL") {
      card.classList.add("verdict-real");
      lowBadge.classList.add("hidden");
    } else {
      card.classList.add("verdict-fake");
      lowBadge.classList.add("hidden");
    }

    badge.classList.add(res.prediction_code === "REAL" ? "real" : "fake");
    badge.textContent = res.prediction;

    document.getElementById("resTimeMs").textContent = String(res.processing_time_ms ?? 0);
    document.getElementById("resTimestamp").textContent = formatDateTime(res.timestamp);
    document.getElementById("resConfidence").textContent = `${Number(res.confidence).toFixed(1)}%`;

    const probReal = Number(res.probabilities?.REAL ?? 0);
    const probFake = Number(res.probabilities?.FAKE ?? 0);

    document.getElementById("probRealVal").textContent = `${probReal.toFixed(1)}%`;
    document.getElementById("probFakeVal").textContent = `${probFake.toFixed(1)}%`;

    // Reset width briefly to trigger smooth transition
    const realBar = document.getElementById("probRealBar");
    const fakeBar = document.getElementById("probFakeBar");
    realBar.style.width = "0%";
    fakeBar.style.width = "0%";
    requestAnimationFrame(() => {
      realBar.style.width = `${probReal}%`;
      fakeBar.style.width = `${probFake}%`;
    });

    document.getElementById("resExplanation").textContent = res.explanation || "";
    document.getElementById("resDisclaimer").textContent = res.disclaimer || "";

    const influences = res.top_influences || {};
    renderTokenChips("realSignalsList", influences.real_signals || [], "real", "impact");
    renderTokenChips("fakeSignalsList", influences.fake_signals || [], "fake", "impact");

    // Render 9 Text Statistics Tiles
    const s = res.statistics || {};
    const statItems = [
      { label: "Total Words", value: s.total_words ?? 0 },
      { label: "Total Characters", value: s.total_characters ?? 0 },
      { label: "Sentence Count", value: s.sentence_count ?? 0 },
      { label: "Avg Sentence Length", value: `${s.avg_sentence_length ?? 0} wds` },
      { label: "Uppercase Words", value: s.uppercase_word_count ?? 0 },
      { label: "Exclamation Marks", value: s.exclamation_count ?? 0 },
      { label: "Question Marks", value: s.question_count ?? 0 },
      { label: "URLs Detected", value: s.url_count ?? 0 },
      { label: "Suspicious Signals", value: s.suspicious_indicator_count ?? 0 },
    ];

    document.getElementById("textStatsGrid").innerHTML = statItems
      .map(
        (item) => `
          <div class="stat-tile">
            <div class="stat-tile-value">${escapeHtml(item.value)}</div>
            <div class="stat-tile-label">${escapeHtml(item.label)}</div>
          </div>
        `
      )
      .join("");

    // Render Suspicious Linguistic Indicators
    const ling = res.linguistic_analysis || {};
    const indicators = ling.indicators || [];
    document.getElementById("indicatorCountPill").textContent = `${indicators.length} detected`;

    const indBox = document.getElementById("indicatorsList");
    if (indicators.length === 0) {
      indBox.innerHTML = `
        <div class="clean-signal-box">
          <strong>No strong sensationalist or manipulative indicators detected.</strong><br>
          Surface phrasing appears relatively neutral. Remember to verify factual claims independently.
        </div>
      `;
    } else {
      indBox.innerHTML = indicators
        .map(
          (ind) => `
            <div class="indicator-item">
              <div class="indicator-header">
                <span class="indicator-title">${escapeHtml(ind.label)}</span>
                <span class="sev-badge sev-${escapeHtml(ind.severity)}">${escapeHtml(ind.severity)}</span>
              </div>
              <p class="indicator-desc">${escapeHtml(ind.explanation)}</p>
            </div>
          `
        )
        .join("");
    }

    panel.classList.remove("hidden");
    refreshIcons();
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ---------------------------------------------------------------------------
  // History Management & Detail Modal
  // ---------------------------------------------------------------------------

  function renderHistoryList() {
    const search = document.getElementById("historySearchInput").value || "";
    const filter = document.getElementById("historyFilterSelect").value || "ALL";
    const sort = document.getElementById("historySortSelect").value || "newest";

    const records = window.TruthLensHistory.query({ search, filter, sort });
    const wrapper = document.getElementById("historyTableWrapper");

    const allCount = window.TruthLensHistory.loadAll().length;
    document.getElementById("historyCountBadge").textContent = String(allCount);

    if (records.length === 0) {
      wrapper.innerHTML = `
        <div class="empty-state compact">
          <i data-lucide="folder-open"></i>
          <p>${allCount === 0 ? "No analysis history yet" : "No matching records found"}</p>
          <span>${
            allCount === 0
              ? "Analyze a news article or sample to build your local history."
              : "Try adjusting your search query or prediction filter."
          }</span>
        </div>
      `;
      refreshIcons();
      return;
    }

    wrapper.innerHTML = records
      .map((r) => {
        const badgeClass = r.prediction_code === "REAL" ? "real" : "fake";
        return `
          <div class="history-row">
            <div class="history-main">
              <div class="history-preview">${escapeHtml(r.preview || r.headline || "Untitled excerpt")}</div>
              <div class="history-sub">
                <span>ID: <code>${escapeHtml(r.analysis_id)}</code></span>
                <span>${escapeHtml(formatDateTime(r.timestamp))}</span>
                <span>Confidence: <strong>${Number(r.confidence).toFixed(1)}%</strong></span>
              </div>
            </div>
            <div class="history-badges">
              <span class="pill-badge ${badgeClass}">${escapeHtml(r.prediction)}</span>
              ${r.is_low_confidence ? `<span class="pill-badge low">Low Conf</span>` : ""}
            </div>
            <div class="history-actions">
              <button class="btn btn-secondary btn-sm" data-view-id="${escapeHtml(r.analysis_id)}" type="button">
                <i data-lucide="eye"></i><span>Details</span>
              </button>
              <button class="icon-btn" data-delete-id="${escapeHtml(r.analysis_id)}" title="Delete record" aria-label="Delete record" type="button">
                <i data-lucide="trash-2"></i>
              </button>
            </div>
          </div>
        `;
      })
      .join("");

    wrapper.querySelectorAll("[data-view-id]").forEach((btn) => {
      btn.addEventListener("click", () => openDetailModal(btn.dataset.viewId));
    });

    wrapper.querySelectorAll("[data-delete-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.deleteId;
        openConfirmModal(
          "Delete Analysis Record",
          "Remove this analysis record from your local browser history?",
          () => {
            window.TruthLensHistory.deleteRecord(id);
            renderHistoryList();
            renderOverview();
            showToast("Record deleted from local history.", "info");
          }
        );
      });
    });

    refreshIcons();
  }

  function openDetailModal(analysisId) {
    const record = window.TruthLensHistory.getById(analysisId);
    if (!record) return;
    modalRecord = record;

    document.getElementById("detailModalTitle").textContent = `${record.prediction} (${Number(record.confidence).toFixed(1)}% Confidence)`;
    document.getElementById("detailModalSubtitle").textContent = `${record.analysis_id} • ${formatDateTime(record.timestamp)}`;

    const stats = record.statistics || {};
    const indicators = record.linguistic_analysis?.indicators || [];

    document.getElementById("detailModalBody").innerHTML = `
      <div class="modal-excerpt-box">${escapeHtml(record.text_excerpt || record.preview || "")}</div>
      <p class="body-copy" style="margin-bottom: 14px;"><strong>Explanation:</strong> ${escapeHtml(record.explanation || "")}</p>
      <div class="stats-grid-9" style="margin-bottom: 16px;">
        <div class="stat-tile"><div class="stat-tile-value">${escapeHtml(stats.total_words ?? 0)}</div><div class="stat-tile-label">Words</div></div>
        <div class="stat-tile"><div class="stat-tile-value">${escapeHtml(stats.sentence_count ?? 0)}</div><div class="stat-tile-label">Sentences</div></div>
        <div class="stat-tile"><div class="stat-tile-value">${escapeHtml(stats.suspicious_indicator_count ?? 0)}</div><div class="stat-tile-label">Indicators</div></div>
      </div>
      <div>
        <strong style="font-size: 0.86rem;">Detected Linguistic Indicators (${indicators.length}):</strong>
        ${
          indicators.length === 0
            ? `<p class="body-copy">None detected.</p>`
            : `<ul class="clean-list">${indicators
                .map((i) => `<li><strong>${escapeHtml(i.label)}:</strong> ${escapeHtml(i.explanation)}</li>`)
                .join("")}</ul>`
        }
      </div>
    `;

    document.getElementById("detailModal").classList.remove("hidden");
    refreshIcons();
  }

  function closeDetailModal() {
    document.getElementById("detailModal").classList.add("hidden");
  }

  function openConfirmModal(title, message, onConfirm) {
    document.getElementById("confirmModalTitle").textContent = title;
    document.getElementById("confirmModalMessage").textContent = message;
    confirmCallback = onConfirm;
    document.getElementById("confirmModal").classList.remove("hidden");
  }

  function closeConfirmModal() {
    document.getElementById("confirmModal").classList.add("hidden");
    confirmCallback = null;
  }

  // ---------------------------------------------------------------------------
  // Sample News Page
  // ---------------------------------------------------------------------------

  function renderSamples() {
    const grid = document.getElementById("samplesGrid");
    grid.innerHTML = EDUCATIONAL_SAMPLES.map(
      (s) => `
        <div class="card sample-card">
          <div>
            <span class="sample-category ${escapeHtml(s.badgeClass)}">${escapeHtml(s.category)}</span>
            <h3 class="sample-title">${escapeHtml(s.headline)}</h3>
            <p class="sample-excerpt">${escapeHtml(s.text)}</p>
          </div>
          <div class="sample-footer">
            <button class="btn btn-secondary btn-sm" data-sample-load="${escapeHtml(s.id)}" type="button">
              <i data-lucide="file-input"></i><span>Load into Analyzer</span>
            </button>
            <button class="btn btn-primary btn-sm" data-sample-run="${escapeHtml(s.id)}" type="button">
              <i data-lucide="play"></i><span>Load &amp; Analyze Live</span>
            </button>
          </div>
        </div>
      `
    ).join("");

    grid.querySelectorAll("[data-sample-load]").forEach((btn) => {
      btn.addEventListener("click", () => loadSample(btn.dataset.sampleLoad, false));
    });

    grid.querySelectorAll("[data-sample-run]").forEach((btn) => {
      btn.addEventListener("click", () => loadSample(btn.dataset.sampleRun, true));
    });

    refreshIcons();
  }

  function loadSample(sampleId, autoAnalyze) {
    const sample = EDUCATIONAL_SAMPLES.find((s) => s.id === sampleId);
    if (!sample) return;

    document.getElementById("headlineInput").value = sample.headline;
    document.getElementById("articleInput").value = sample.text;
    clearAnalyzeError();
    updateInputCounters();
    navigateTo("analyze");

    if (autoAnalyze) {
      submitAnalysis();
    } else {
      showToast("Educational sample loaded into analyzer.", "info");
    }
  }

  // ---------------------------------------------------------------------------
  // Report Exports (TXT, JSON, Print)
  // ---------------------------------------------------------------------------

  function downloadFile(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportReportTxt(record) {
    if (!record) return;
    const stats = record.statistics || {};
    const indicators = record.linguistic_analysis?.indicators || [];
    const model = record.model_summary || {};

    const lines = [
      "================================================================",
      "TRUTHLENS AI - NEWS TEXT ANALYSIS REPORT",
      "================================================================",
      `Analysis ID      : ${record.analysis_id}`,
      `Timestamp        : ${formatDateTime(record.timestamp)}`,
      `Prediction       : ${record.prediction}`,
      `Model Confidence : ${Number(record.confidence).toFixed(2)}%`,
      `Low Confidence   : ${record.is_low_confidence ? "YES (Below Clarity Threshold)" : "No"}`,
      `Probabilities    : REAL=${record.probabilities?.REAL ?? 0}% | FAKE=${record.probabilities?.FAKE ?? 0}%`,
      "",
      "--- EXPLANATION ---",
      record.explanation || "",
      "",
      "--- SUBMITTED EXCERPT ---",
      record.text_excerpt || record.preview || "",
      "",
      "--- TEXT STATISTICS ---",
      `Total Words          : ${stats.total_words ?? 0}`,
      `Total Characters     : ${stats.total_characters ?? 0}`,
      `Sentence Count       : ${stats.sentence_count ?? 0}`,
      `Avg Sentence Length  : ${stats.avg_sentence_length ?? 0} words`,
      `Uppercase Words      : ${stats.uppercase_word_count ?? 0}`,
      `Exclamation Marks    : ${stats.exclamation_count ?? 0}`,
      `Question Marks       : ${stats.question_count ?? 0}`,
      `URLs Detected        : ${stats.url_count ?? 0}`,
      `Suspicious Signals   : ${stats.suspicious_indicator_count ?? 0}`,
      "",
      "--- LINGUISTIC INDICATORS ---",
      ...(indicators.length === 0
        ? ["No strong sensationalist indicators detected."]
        : indicators.map((i) => `[${String(i.severity).toUpperCase()}] ${i.label}: ${i.explanation}`)),
      "",
      "--- MODEL INFORMATION ---",
      `Model Name         : ${model.model_name || "TruthLens NLP Classifier"}`,
      `Algorithm          : ${model.algorithm || "TF-IDF + Logistic Regression"}`,
      `Dataset            : ${model.dataset_name || "ISOT Fake News Dataset"}`,
      "",
      "--- IMPORTANT DISCLAIMER ---",
      record.disclaimer ||
        "This prediction reflects statistical NLP classification confidence, not factual verification.",
      "================================================================",
    ];

    downloadFile(lines.join("\n"), `truthlens-report-${record.analysis_id}.txt`, "text/plain;charset=utf-8");
    showToast("TXT report downloaded.", "success");
  }

  function exportReportJson(record) {
    if (!record) return;
    downloadFile(
      JSON.stringify(record, null, 2),
      `truthlens-report-${record.analysis_id}.json`,
      "application/json;charset=utf-8"
    );
    showToast("JSON report downloaded.", "success");
  }

  function printReport(record) {
    if (!record) return;
    const stats = record.statistics || {};
    const indicators = record.linguistic_analysis?.indicators || [];
    const model = record.model_summary || {};
    const printBox = document.getElementById("printReportArea");

    printBox.innerHTML = `
      <div class="print-header">
        <h1>TruthLens AI – Analysis Report</h1>
        <p><strong>Analysis ID:</strong> ${escapeHtml(record.analysis_id)} | <strong>Timestamp:</strong> ${escapeHtml(formatDateTime(record.timestamp))}</p>
      </div>
      <div class="print-section">
        <h2>Classification Summary</h2>
        <p><strong>Prediction:</strong> ${escapeHtml(record.prediction)} ${record.is_low_confidence ? "(Low Confidence)" : ""}</p>
        <p><strong>Model Confidence:</strong> ${Number(record.confidence).toFixed(2)}% (REAL: ${record.probabilities?.REAL ?? 0}%, FAKE: ${record.probabilities?.FAKE ?? 0}%)</p>
        <p>${escapeHtml(record.explanation || "")}</p>
      </div>
      <div class="print-section">
        <h2>Analyzed Excerpt</h2>
        <p>${escapeHtml(record.text_excerpt || record.preview || "")}</p>
      </div>
      <div class="print-section">
        <h2>Text Statistics &amp; Linguistic Indicators</h2>
        <p>Words: ${stats.total_words ?? 0} | Characters: ${stats.total_characters ?? 0} | Sentences: ${stats.sentence_count ?? 0} | Avg Length: ${stats.avg_sentence_length ?? 0} | Uppercase Words: ${stats.uppercase_word_count ?? 0} | Exclamations: ${stats.exclamation_count ?? 0} | Questions: ${stats.question_count ?? 0} | URLs: ${stats.url_count ?? 0}</p>
        ${
          indicators.length === 0
            ? "<p>No strong sensationalist indicators detected.</p>"
            : `<ul>${indicators
                .map((i) => `<li><strong>${escapeHtml(i.label)} (${escapeHtml(i.severity)}):</strong> ${escapeHtml(i.explanation)}</li>`)
                .join("")}</ul>`
        }
      </div>
      <div class="print-section">
        <h2>Model &amp; Disclaimer</h2>
        <p><strong>Model:</strong> ${escapeHtml(model.model_name || "TruthLens NLP Classifier")} — ${escapeHtml(model.algorithm || "TF-IDF + Logistic Regression")}</p>
        <p><em>${escapeHtml(record.disclaimer || "")}</em></p>
      </div>
    `;

    window.print();
  }

  // ---------------------------------------------------------------------------
  // Event Binding & Initialization
  // ---------------------------------------------------------------------------

  function init() {
    // Navigation buttons
    document.querySelectorAll("[data-nav]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo(el.dataset.nav);
      });
    });

    document.getElementById("openSidebarBtn").addEventListener("click", openMobileSidebar);
    document.getElementById("closeSidebarBtn").addEventListener("click", closeMobileSidebar);
    document.getElementById("sidebarBackdrop").addEventListener("click", closeMobileSidebar);

    document.getElementById("exploreHowItWorksBtn").addEventListener("click", () => {
      const target = document.getElementById("howItWorksSection");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    // Analyze Form
    document.getElementById("headlineInput").addEventListener("input", updateInputCounters);
    document.getElementById("articleInput").addEventListener("input", updateInputCounters);
    document.getElementById("analyzeForm").addEventListener("submit", submitAnalysis);

    document.getElementById("clearInputBtn").addEventListener("click", () => {
      document.getElementById("headlineInput").value = "";
      document.getElementById("articleInput").value = "";
      clearAnalyzeError();
      updateInputCounters();
      document.getElementById("analysisResultPanel").classList.add("hidden");
      currentResult = null;
    });

    document.getElementById("goToSamplesBtn").addEventListener("click", () => navigateTo("samples"));

    // Export Buttons (Analyze Result)
    document.getElementById("downloadTxtBtn").addEventListener("click", () => exportReportTxt(currentResult));
    document.getElementById("downloadJsonBtn").addEventListener("click", () => exportReportJson(currentResult));
    document.getElementById("printReportBtn").addEventListener("click", () => printReport(currentResult));

    // History Filters
    document.getElementById("historySearchInput").addEventListener("input", renderHistoryList);
    document.getElementById("historyFilterSelect").addEventListener("change", renderHistoryList);
    document.getElementById("historySortSelect").addEventListener("change", renderHistoryList);

    document.getElementById("clearAllHistoryBtn").addEventListener("click", () => {
      if (window.TruthLensHistory.loadAll().length === 0) {
        showToast("Analysis history is already empty.", "info");
        return;
      }
      openConfirmModal(
        "Clear All Analysis History",
        "This will permanently delete all saved analysis records from this browser's LocalStorage. Continue?",
        () => {
          window.TruthLensHistory.clearAll();
          renderHistoryList();
          renderOverview();
          showToast("All local analysis history cleared.", "success");
        }
      );
    });

    // Detail Modal Actions
    document.getElementById("closeDetailModalBtn").addEventListener("click", closeDetailModal);
    document.getElementById("modalCloseFooterBtn").addEventListener("click", closeDetailModal);
    document.getElementById("modalDownloadTxtBtn").addEventListener("click", () => exportReportTxt(modalRecord));
    document.getElementById("modalDownloadJsonBtn").addEventListener("click", () => exportReportJson(modalRecord));
    document.getElementById("modalPrintBtn").addEventListener("click", () => printReport(modalRecord));
    document.getElementById("detailModal").addEventListener("click", (e) => {
      if (e.target.id === "detailModal") closeDetailModal();
    });

    // Confirmation Modal Actions
    document.getElementById("closeConfirmModalBtn").addEventListener("click", closeConfirmModal);
    document.getElementById("confirmCancelBtn").addEventListener("click", closeConfirmModal);
    document.getElementById("confirmModal").addEventListener("click", (e) => {
      if (e.target.id === "confirmModal") closeConfirmModal();
    });
    document.getElementById("confirmProceedBtn").addEventListener("click", () => {
      if (typeof confirmCallback === "function") confirmCallback();
      closeConfirmModal();
    });

    // Global Escape key handler for modals and mobile sidebar
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDetailModal();
        closeConfirmModal();
        closeMobileSidebar();
      }
    });

    // Initialize sections & status
    renderSamples();
    updateInputCounters();
    renderOverview();
    loadHealthAndModelInfo();

    const initialHash = window.location.hash.replace("#", "");
    if (initialHash && PAGE_META[initialHash]) {
      navigateTo(initialHash);
    }

    refreshIcons();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
