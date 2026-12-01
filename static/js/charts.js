/**
 * TruthLens AI – Dynamic Chart.js Visualizations
 */

window.TruthLensCharts = (() => {
  let distChart = null;
  let activityChart = null;
  let modelMetricsChart = null;

  const FONT_FAMILY = "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";

  function toggleEmpty(emptyId, hasData) {
    const el = document.getElementById(emptyId);
    if (!el) return;
    el.classList.toggle("hidden", hasData);
  }

  function updateDistributionChart(records) {
    const canvas = document.getElementById("distributionChart");
    if (!canvas || typeof Chart === "undefined") return;

    const hasData = records.length > 0;
    toggleEmpty("distEmptyState", hasData);
    canvas.style.display = hasData ? "block" : "none";

    if (!hasData) {
      if (distChart) {
        distChart.destroy();
        distChart = null;
      }
      return;
    }

    const realHigh = records.filter((r) => r.prediction_code === "REAL" && !r.is_low_confidence).length;
    const fakeHigh = records.filter((r) => r.prediction_code === "FAKE" && !r.is_low_confidence).length;
    const lowConf = records.filter((r) => r.is_low_confidence).length;

    const dataValues = [realHigh, fakeHigh, lowConf];

    if (distChart) {
      distChart.data.datasets[0].data = dataValues;
      distChart.update();
      return;
    }

    distChart = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: ["REAL NEWS", "FAKE NEWS", "Low Confidence"],
        datasets: [
          {
            data: dataValues,
            backgroundColor: ["#16A34A", "#DC2626", "#D97706"],
            borderColor: "#FFFFFF",
            borderWidth: 3,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              font: { family: FONT_FAMILY, size: 12, weight: "600" },
              color: "#475569",
              padding: 16,
              usePointStyle: true,
              pointStyle: "circle",
            },
          },
        },
      },
    });
  }

  function updateActivityChart(records) {
    const canvas = document.getElementById("activityChart");
    if (!canvas || typeof Chart === "undefined") return;

    const hasData = records.length > 0;
    toggleEmpty("activityEmptyState", hasData);
    canvas.style.display = hasData ? "block" : "none";

    if (!hasData) {
      if (activityChart) {
        activityChart.destroy();
        activityChart = null;
      }
      return;
    }

    // Group analyses by local calendar day (up to last 7 active days)
    const buckets = new Map();
    const sorted = [...records].sort(
      (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
    );

    for (const r of sorted) {
      const d = new Date(r.timestamp);
      const key = Number.isNaN(d.getTime())
        ? "Today"
        : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
      if (!buckets.has(key)) {
        buckets.set(key, { real: 0, fake: 0 });
      }
      const b = buckets.get(key);
      if (r.prediction_code === "REAL") b.real += 1;
      else b.fake += 1;
    }

    const entries = Array.from(buckets.entries()).slice(-7);
    const labels = entries.map(([day]) => day);
    const realSeries = entries.map(([, v]) => v.real);
    const fakeSeries = entries.map(([, v]) => v.fake);

    if (activityChart) {
      activityChart.data.labels = labels;
      activityChart.data.datasets[0].data = realSeries;
      activityChart.data.datasets[1].data = fakeSeries;
      activityChart.update();
      return;
    }

    activityChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "REAL NEWS",
            data: realSeries,
            backgroundColor: "#16A34A",
            borderRadius: 6,
            maxBarThickness: 28,
          },
          {
            label: "FAKE NEWS",
            data: fakeSeries,
            backgroundColor: "#DC2626",
            borderRadius: 6,
            maxBarThickness: 28,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            stacked: true,
            grid: { display: false },
            ticks: { color: "#64748B", font: { family: FONT_FAMILY, size: 12 } },
          },
          y: {
            stacked: true,
            beginAtZero: true,
            ticks: {
              stepSize: 1,
              precision: 0,
              color: "#64748B",
              font: { family: FONT_FAMILY, size: 12 },
            },
            grid: { color: "#F1F5F9" },
          },
        },
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              font: { family: FONT_FAMILY, size: 12, weight: "600" },
              color: "#475569",
              usePointStyle: true,
              pointStyle: "circle",
            },
          },
        },
      },
    });
  }

  function updateModelMetricsChart(metrics) {
    const canvas = document.getElementById("modelMetricsChart");
    if (!canvas || typeof Chart === "undefined") return;

    const hasMetrics = Boolean(metrics && metrics.per_class);
    toggleEmpty("modelMetricsEmptyState", hasMetrics);
    canvas.style.display = hasMetrics ? "block" : "none";
    if (!hasMetrics) return;

    const real = metrics.per_class.REAL || {};
    const fake = metrics.per_class.FAKE || {};

    const realData = [
      Number(((real.precision || 0) * 100).toFixed(2)),
      Number(((real.recall || 0) * 100).toFixed(2)),
      Number(((real.f1_score || 0) * 100).toFixed(2)),
    ];
    const fakeData = [
      Number(((fake.precision || 0) * 100).toFixed(2)),
      Number(((fake.recall || 0) * 100).toFixed(2)),
      Number(((fake.f1_score || 0) * 100).toFixed(2)),
    ];

    if (modelMetricsChart) {
      modelMetricsChart.data.datasets[0].data = realData;
      modelMetricsChart.data.datasets[1].data = fakeData;
      modelMetricsChart.update();
      return;
    }

    modelMetricsChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: ["Precision (%)", "Recall (%)", "F1-Score (%)"],
        datasets: [
          {
            label: "REAL NEWS Class",
            data: realData,
            backgroundColor: "#2563EB",
            borderRadius: 6,
            maxBarThickness: 32,
          },
          {
            label: "FAKE NEWS Class",
            data: fakeData,
            backgroundColor: "#60A5FA",
            borderRadius: 6,
            maxBarThickness: 32,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: "#64748B", font: { family: FONT_FAMILY, size: 12 } },
          },
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: "#64748B", font: { family: FONT_FAMILY, size: 12 } },
            grid: { color: "#F1F5F9" },
          },
        },
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              font: { family: FONT_FAMILY, size: 12, weight: "600" },
              color: "#475569",
              usePointStyle: true,
            },
          },
        },
      },
    });
  }

  return {
    updateDistributionChart,
    updateActivityChart,
    updateModelMetricsChart,
  };
})();
