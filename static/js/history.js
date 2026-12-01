/**
 * TruthLens AI – LocalStorage History Manager
 * Stores non-sensitive analysis records locally in the user's browser.
 */

window.TruthLensHistory = (() => {
  const STORAGE_KEY = "truthlens_analysis_history_v1";
  const MAX_RECORDS = 200;

  function isValidRecord(item) {
    return (
      item &&
      typeof item === "object" &&
      typeof item.analysis_id === "string" &&
      item.analysis_id.length > 0 &&
      (item.prediction_code === "REAL" || item.prediction_code === "FAKE") &&
      typeof item.confidence === "number" &&
      Number.isFinite(item.confidence)
    );
  }

  function loadAll() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter(isValidRecord) : [];
    } catch (_err) {
      return [];
    }
  }

  function saveAll(records) {
    try {
      const trimmed = records.slice(0, MAX_RECORDS);
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
      return true;
    } catch (_err) {
      return false;
    }
  }

  function addRecord(analysisResult) {
    const records = loadAll();
    const record = {
      analysis_id: analysisResult.analysis_id,
      timestamp: analysisResult.timestamp,
      headline: analysisResult.headline || "",
      preview: analysisResult.preview,
      text_excerpt: analysisResult.text_excerpt,
      prediction: analysisResult.prediction,
      prediction_code: analysisResult.prediction_code,
      confidence: analysisResult.confidence,
      probabilities: analysisResult.probabilities,
      is_low_confidence: Boolean(analysisResult.is_low_confidence),
      explanation: analysisResult.explanation,
      processing_time_ms: analysisResult.processing_time_ms,
      statistics: analysisResult.statistics,
      linguistic_analysis: analysisResult.linguistic_analysis,
      top_influences: analysisResult.top_influences,
      model_summary: analysisResult.model_summary,
      disclaimer: analysisResult.disclaimer,
    };

    const next = [record, ...records.filter((r) => r.analysis_id !== record.analysis_id)];
    saveAll(next);
    return record;
  }

  function deleteRecord(analysisId) {
    const records = loadAll();
    const next = records.filter((r) => r.analysis_id !== analysisId);
    saveAll(next);
    return next;
  }

  function clearAll() {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
      return true;
    } catch (_err) {
      return false;
    }
  }

  function getById(analysisId) {
    return loadAll().find((r) => r.analysis_id === analysisId) || null;
  }

  function getStats() {
    const records = loadAll();
    const total = records.length;
    const real = records.filter((r) => r.prediction_code === "REAL").length;
    const fake = records.filter((r) => r.prediction_code === "FAKE").length;
    const lowConf = records.filter((r) => r.is_low_confidence).length;
    return { total, real, fake, lowConf };
  }

  function query({ search = "", filter = "ALL", sort = "newest" } = {}) {
    let records = loadAll();
    const q = search.trim().toLowerCase();

    if (q) {
      records = records.filter((r) => {
        const hay = `${r.analysis_id} ${r.headline || ""} ${r.preview || ""} ${r.prediction || ""}`.toLowerCase();
        return hay.includes(q);
      });
    }

    if (filter === "REAL") {
      records = records.filter((r) => r.prediction_code === "REAL");
    } else if (filter === "FAKE") {
      records = records.filter((r) => r.prediction_code === "FAKE");
    } else if (filter === "LOW") {
      records = records.filter((r) => Boolean(r.is_low_confidence));
    }

    records.sort((a, b) => {
      const ta = new Date(a.timestamp).getTime() || 0;
      const tb = new Date(b.timestamp).getTime() || 0;
      return sort === "oldest" ? ta - tb : tb - ta;
    });

    return records;
  }

  return {
    loadAll,
    addRecord,
    deleteRecord,
    clearAll,
    getById,
    getStats,
    query,
  };
})();
