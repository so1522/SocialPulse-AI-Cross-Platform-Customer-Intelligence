/* ═══════════════════════════════════════════════════════════════════
   SocialAI Intelligence Suite — Frontend Application Logic
   Matches Flowchart: User Login -> Input Selection (Twitter, Reddit, CSV) ->
   Collection -> Unified Dataset -> Preprocessing -> Cleaned Text ->
   [Branch A: TF-IDF + Linear SVC -> Sentiment] & [Branch B: Emotion Analysis -> Emotion Prediction] ->
   Result Aggregation -> Dashboard -> Charts & Visualizations -> Final Report -> End
   ═══════════════════════════════════════════════════════════════════ */

(function () {
  "use strict";

  // ── State Variables ──────────────────────────────────────────────
  let currentRunData = null;
  let activePlatformFilter = "all";
  let sentimentDonutChart = null;
  let emotionRadarChart = null;
  let uploadedCsvContent = null;

  const EMOTION_EMOJIS = {
    joy: "😊", sadness: "😢", anger: "😠", fear: "😨",
    surprise: "😲", disgust: "🤢", anticipation: "🤩", trust: "🤝"
  };

  const EMOTION_COLORS = {
    joy: "rgba(250, 204, 21, 0.8)",
    sadness: "rgba(96, 165, 250, 0.8)",
    anger: "rgba(248, 113, 113, 0.8)",
    fear: "rgba(167, 139, 250, 0.8)",
    surprise: "rgba(52, 211, 153, 0.8)",
    disgust: "rgba(161, 98, 7, 0.8)",
    anticipation: "rgba(251, 146, 60, 0.8)",
    trust: "rgba(99, 102, 241, 0.8)"
  };

  // ── DOM References ───────────────────────────────────────────────
  const sourceItems = document.querySelectorAll(".source-item");
  const queryInput = document.getElementById("query-keyword");
  const btnRun = document.getElementById("btn-run-pipeline");
  const btnLoader = document.getElementById("btn-loader");
  const errorBox = document.getElementById("pipeline-error");

  const btnToggleUpload = document.getElementById("btn-toggle-upload");
  const csvUploadSection = document.getElementById("csv-upload-section");
  const dropZone = document.getElementById("drop-zone");
  const csvFileInput = document.getElementById("csv-file-input");
  const csvFileName = document.getElementById("csv-file-name");

  // Playground Elements
  const playgroundInput = document.getElementById("playground-input");
  const btnTestSingle = document.getElementById("btn-test-single");
  const btnTestText = document.getElementById("btn-test-text");
  const btnTestLoader = document.getElementById("btn-test-loader");
  const playgroundResultBox = document.getElementById("playground-result-box");
  const samplePills = document.querySelectorAll(".sample-pill");

  const themeToggle = document.getElementById("theme-toggle");
  let isDarkMode = true;

  // ── Theme Switcher ───────────────────────────────────────────────
  themeToggle.addEventListener("click", () => {
    isDarkMode = !isDarkMode;
    document.documentElement.setAttribute("data-theme", isDarkMode ? "" : "light");
    themeToggle.textContent = isDarkMode ? "🌙" : "☀️";
  });

  // ── Source Selection Handlers ────────────────────────────────────
  sourceItems.forEach((item) => {
    item.addEventListener("click", () => {
      sourceItems.forEach((s) => s.classList.remove("active"));
      item.classList.add("active");
      const radio = item.querySelector("input[type='radio']");
      if (radio) radio.checked = true;

      const choice = item.dataset.source;
      if (choice === "csv") {
        csvUploadSection.classList.remove("hidden");
      } else {
        if (!uploadedCsvContent) {
          csvUploadSection.classList.add("hidden");
        }
      }
    });
  });

  function getSelectedSource() {
    const checked = document.querySelector("input[name='source-choice']:checked");
    return checked ? checked.value : "all";
  }

  // ── CSV Upload Handlers ──────────────────────────────────────────
  btnToggleUpload.addEventListener("click", () => {
    csvUploadSection.classList.toggle("hidden");
  });

  dropZone.addEventListener("click", () => csvFileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleCsvFile(file);
  });

  csvFileInput.addEventListener("change", () => {
    const file = csvFileInput.files[0];
    if (file) handleCsvFile(file);
  });

  function handleCsvFile(file) {
    if (!file.name.endsWith(".csv")) {
      showError("Please upload a valid .csv file.");
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      uploadedCsvContent = e.target.result;
      csvFileName.textContent = `📄 Loaded: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      csvFileName.hidden = false;
      hideError();
      // Activate the CSV card tab
      const csvCard = document.getElementById("card-csv-choice");
      if (csvCard) csvCard.click();
    };
    reader.readAsText(file);
  }

  // ── Flowchart Animation Helper ───────────────────────────────────
  function pulseFlowchartStep(stepId) {
    const el = document.getElementById(stepId);
    if (el) {
      el.classList.add("active");
      setTimeout(() => el.classList.remove("active"), 1200);
    }
  }

  // ── Live Single-Statement Playground Handler ─────────────────────
  samplePills.forEach((pill) => {
    pill.addEventListener("click", () => {
      playgroundInput.value = pill.dataset.text;
      btnTestSingle.click();
    });
  });

  btnTestSingle.addEventListener("click", async () => {
    const text = playgroundInput.value.trim();
    if (!text) {
      playgroundInput.focus();
      return;
    }

    btnTestText.hidden = true;
    btnTestLoader.hidden = false;
    btnTestSingle.disabled = true;

    pulseFlowchartStep("step-preprocess");

    try {
      const res = await fetch("/api/pipeline/predict_single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text })
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");

      // Display results in Playground Box
      document.getElementById("res-raw-text").textContent = data.raw_text;
      document.getElementById("res-clean-text").textContent = data.cleaned_text || "(empty after stopword removal)";

      // Branch A: Linear SVC Sentiment
      const sentBadge = document.getElementById("res-sentiment-badge");
      const sent = data.sentiment || "Neutral";
      sentBadge.textContent = sent;
      sentBadge.className = `pred-sentiment-badge ${sent.toLowerCase()}`;

      const confPct = Math.round((data.confidence || 0.8) * 100);
      document.getElementById("res-sentiment-conf").textContent = `Linear SVC Confidence: ${confPct}% (Polarity score: ${data.sentiment_score})`;

      const sentBar = document.getElementById("res-sentiment-bar");
      sentBar.style.width = `${confPct}%`;
      sentBar.className = `sent-bar-fill ${sent === "Positive" ? "pos" : (sent === "Negative" ? "neg" : "neu")}`;

      // Branch B: Emotion Detection
      const emoBadge = document.getElementById("res-emotion-badge");
      const domEmo = data.dominant_emotion || "trust";
      emoBadge.textContent = `${EMOTION_EMOJIS[domEmo] || "🎭"} ${capitalize(domEmo)}`;

      const emoList = document.getElementById("res-top-emotions");
      emoList.innerHTML = "";
      const emos = data.emotions || {};
      const sortedEmos = Object.entries(emos).sort((a, b) => b[1] - a[1]).slice(0, 4);
      sortedEmos.forEach(([k, v]) => {
        const chip = document.createElement("span");
        chip.className = "top-emo-chip";
        chip.innerHTML = `${EMOTION_EMOJIS[k] || ""} ${k}: <strong>${Math.round(v * 100)}%</strong>`;
        emoList.appendChild(chip);
      });

      playgroundResultBox.classList.remove("hidden");
      pulseFlowchartStep("step-aggregation");
    } catch (err) {
      alert("Error: " + err.message);
    } finally {
      btnTestText.hidden = false;
      btnTestLoader.hidden = true;
      btnTestSingle.disabled = false;
    }
  });

  // ── Pipeline Runner Execution ────────────────────────────────────
  btnRun.addEventListener("click", async () => {
    hideError();
    setLoading(true);

    const source = getSelectedSource();
    const query = queryInput.value.trim();

    pulseFlowchartStep("step-collection");

    try {
      let endpoint = "/api/pipeline/run";
      let payload = { sources: [source], query: query };

      if (source === "csv" && uploadedCsvContent) {
        endpoint = "/api/pipeline/upload_csv";
        payload = { csv_content: uploadedCsvContent, query: query };
      }

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to execute pipeline.");

      currentRunData = data;
      renderDashboard(data);
      pulseFlowchartStep("step-dashboard");
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  // ── Render Full Dashboard ────────────────────────────────────────
  function renderDashboard(data) {
    const sent = data.sentiment_summary || {};
    const emo = data.emotion_summary || {};
    const genai = data.genai_insights || {};
    const trends = data.trend_data || {};
    const topics = data.topics || [];
    const records = data.records || [];

    // 1. Executive KPIs
    document.getElementById("kpi-total").textContent = sent.total_records ?? 0;
    document.getElementById("kpi-sources-badge").textContent = data.data_source || "Twitter & Reddit";

    const nss = trends.net_sentiment_score ?? 0;
    const nssEl = document.getElementById("kpi-nss");
    nssEl.textContent = (nss > 0 ? "+" : "") + nss.toFixed(1);
    nssEl.className = "kpi-number " + (nss > 15 ? "pos" : (nss < -15 ? "neg" : "primary"));

    const domEmo = emo.dominant || "trust";
    document.getElementById("kpi-dominant-emotion").textContent = `${EMOTION_EMOJIS[domEmo] || "🎭"} ${capitalize(domEmo)}`;

    // 2. Sentiment Donut & Bars (Linear SVC)
    renderSentimentCharts(sent);

    // 3. Emotion Radar (GoEmotions)
    renderEmotionRadar(emo.profile || {});

    // 4. Cross-Platform Benchmark Table (Twitter vs Reddit vs CSV)
    renderBenchmarkTable(trends.platform_breakdown || trends.platforms || {});

    // 6. Topics & Alerts
    renderTopics(topics);
    renderAlerts(genai.alerts || []);

    // 7. Generative AI Recommendations & Executive Summary
    renderGenAISection(genai, data.run_id);

    // 8. Unified Records Table
    renderRecordsTable(records);
  }

  // ── Render Sentiment Charts (Branch A) ───────────────────────────
  function renderSentimentCharts(sent) {
    const pos = sent.positive_count || 0;
    const neg = sent.negative_count || 0;
    const neu = sent.neutral_count || 0;

    // Donut Chart
    if (sentimentDonutChart) sentimentDonutChart.destroy();
    const ctxD = document.getElementById("sentiment-donut-chart").getContext("2d");
    sentimentDonutChart = new Chart(ctxD, {
      type: "doughnut",
      data: {
        labels: ["Positive", "Negative", "Neutral"],
        datasets: [{
          data: [pos, neg, neu],
          backgroundColor: ["#22c55e", "#ef4444", "#f59e0b"],
          borderWidth: 0,
          hoverOffset: 4
        }]
      },
      options: {
        responsive: false,
        cutout: "72%",
        plugins: {
          legend: { position: "bottom", labels: { color: "#94a3b8", font: { size: 11 } } }
        }
      }
    });

    // Breakdown Bars
    const container = document.getElementById("sentiment-breakdown-bars");
    container.innerHTML = `
      <div class="sent-bar-row">
        <span class="sent-bar-label">Positive</span>
        <div class="sent-bar-track"><div class="sent-bar-fill pos" style="width: ${sent.positive_pct}%"></div></div>
        <span class="sent-bar-val" style="color:var(--pos);">${sent.positive_pct}% (${pos})</span>
      </div>
      <div class="sent-bar-row">
        <span class="sent-bar-label">Negative</span>
        <div class="sent-bar-track"><div class="sent-bar-fill neg" style="width: ${sent.negative_pct}%"></div></div>
        <span class="sent-bar-val" style="color:var(--neg);">${sent.negative_pct}% (${neg})</span>
      </div>
      <div class="sent-bar-row">
        <span class="sent-bar-label">Neutral</span>
        <div class="sent-bar-track"><div class="sent-bar-fill neu" style="width: ${sent.neutral_pct}%"></div></div>
        <span class="sent-bar-val" style="color:var(--neu);">${sent.neutral_pct}% (${neu})</span>
      </div>
    `;
  }

  // ── Render Emotion Radar (Branch B) ──────────────────────────────
  function renderEmotionRadar(profile) {
    const labels = Object.keys(profile);
    const values = labels.map((k) => Math.round((profile[k] || 0) * 100));

    if (emotionRadarChart) emotionRadarChart.destroy();
    const ctxR = document.getElementById("emotion-radar-chart").getContext("2d");
    emotionRadarChart = new Chart(ctxR, {
      type: "radar",
      data: {
        labels: labels.map((l) => `${EMOTION_EMOJIS[l] || ""} ${capitalize(l)}`),
        datasets: [{
          data: values,
          backgroundColor: "rgba(99, 102, 241, 0.25)",
          borderColor: "rgba(99, 102, 241, 0.85)",
          borderWidth: 2,
          pointBackgroundColor: labels.map((l) => EMOTION_COLORS[l] || "#6366f1"),
          pointRadius: 4
        }]
      },
      options: {
        responsive: false,
        plugins: { legend: { display: false } },
        scales: {
          r: {
            min: 0,
            max: Math.max(...values, 35),
            ticks: { display: false },
            grid: { color: "rgba(255, 255, 255, 0.08)" },
            angleLines: { color: "rgba(255, 255, 255, 0.08)" },
            pointLabels: { font: { size: 10 }, color: "#cbd5e1" }
          }
        }
      }
    });
  }

  // ── Render Benchmark Table (Twitter vs Reddit vs CSV) ─────────────
  function renderBenchmarkTable(platforms) {
    const tbody = document.getElementById("benchmark-tbody");
    tbody.innerHTML = "";

    const entries = Object.entries(platforms);
    if (!entries.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--muted)">No platform data available.</td></tr>`;
      return;
    }

    entries.forEach(([platform, data]) => {
      let icon = "🌐";
      const pLower = platform.toLowerCase();
      if (pLower.includes("twitter")) icon = "🐦";
      else if (pLower.includes("reddit")) icon = "🤖";
      else if (pLower.includes("csv") || pLower.includes("custom")) icon = "📁";

      const posPct = data.positive_pct || 0;
      const negPct = data.negative_pct || 0;

      let assessment = "Balanced Discourse";
      let assessmentCls = "neu";
      if (posPct > 50) { assessment = "Strong Advocate Channel"; assessmentCls = "pos"; }
      else if (negPct > 45) { assessment = "High Friction / Churn Risk"; assessmentCls = "neg"; }

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${icon} ${platform}</strong></td>
        <td>${data.total || 0}</td>
        <td><strong style="color:var(--pos);">${posPct}%</strong></td>
        <td><strong style="color:var(--neg);">${negPct}%</strong></td>
        <td>${data.avg_engagement || 0} / post</td>
        <td><span class="badge-sentiment ${assessmentCls}">${assessment}</span></td>
      `;
      tbody.appendChild(tr);
    });
  }

  // ── Render Topics & Alerts ───────────────────────────────────────
  function renderTopics(topics) {
    const container = document.getElementById("topic-chips-container");
    if (!container) return;
    container.innerHTML = "";
    if (!topics.length) {
      container.innerHTML = `<p style="color:var(--muted);font-size:0.85rem;">No trending topics detected.</p>`;
      return;
    }
    topics.forEach((t) => {
      const chip = document.createElement("span");
      chip.className = "topic-chip";
      chip.innerHTML = `${t.topic} <span class="topic-badge-count">${t.mention_count}</span>`;
      container.appendChild(chip);
    });
  }

  function renderAlerts(alerts) {
    const container = document.getElementById("alerts-container");
    if (!container) return;
    container.innerHTML = "";
    if (!alerts.length) {
      container.innerHTML = `
        <div class="alert-item clean">
          <span>✅ No high-severity reputation or churn alerts detected in this dataset.</span>
        </div>
      `;
      return;
    }
    alerts.forEach((alertText) => {
      const item = document.createElement("div");
      item.className = "alert-item";
      item.innerHTML = `<span>${alertText}</span>`;
      container.appendChild(item);
    });
  }

  // ── Render GenAI Strategic Decisions & Final Report ───────────────
  function renderGenAISection(genai, runId) {
    document.getElementById("summary-health-tag").textContent = `Status: ${genai.health_status || "Evaluated"}`;
    document.getElementById("genai-executive-summary").textContent = genai.executive_summary || "Synthesis complete.";

    if (runId) {
      document.getElementById("btn-view-report").href = `/report/${runId}`;
    }

    const recsGrid = document.getElementById("recommendations-grid");
    if (!recsGrid) return;
    recsGrid.innerHTML = "";

    const recs = genai.recommendations || [];
    recs.forEach((rec) => {
      const card = document.createElement("div");
      card.className = `rec-item-card ${rec.priority.toLowerCase()}`;
      card.innerHTML = `
        <div class="rec-dept-row">
          <span class="rec-dept-name">${rec.department}</span>
          <span class="rec-prio-badge ${rec.priority.toLowerCase()}">Priority: ${rec.priority}</span>
        </div>
        <p class="rec-issue-txt"><strong>Issue:</strong> ${rec.issue}</p>
        <div class="rec-action-box">${rec.recommendation}</div>
        <p class="rec-impact-txt">🎯 Expected Outcome: ${rec.expected_impact}</p>
      `;
      recsGrid.appendChild(card);
    });
  }

  // ── Render Feed Records Explorer (Raw vs Cleaned Text) ────────────
  function renderRecordsTable(records) {
    const tbody = document.getElementById("records-tbody");
    if (!tbody || !records) return;
    tbody.innerHTML = "";

    const filtered = records.filter((r) => {
      if (activePlatformFilter === "all") return true;
      const s = (r.source || "").toLowerCase();
      if (activePlatformFilter === "twitter") return s.includes("twitter");
      if (activePlatformFilter === "reddit") return s.includes("reddit");
      if (activePlatformFilter === "csv") return s.includes("csv") || s.includes("custom") || s.includes("upload");
      return true;
    });

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:2rem;color:var(--muted)">No records matching current filter.</td></tr>`;
      return;
    }

    filtered.forEach((r) => {
      const tr = document.createElement("tr");
      let icon = "🌐";
      const sLower = (r.source || "").toLowerCase();
      if (sLower.includes("twitter")) icon = "🐦";
      else if (sLower.includes("reddit")) icon = "🤖";
      else if (sLower.includes("csv") || sLower.includes("upload")) icon = "📁";

      const sentCls = (r.sentiment || "neu").toLowerCase();
      const emoIcon = EMOTION_EMOJIS[r.dominant_emotion] || "🎭";

      tr.innerHTML = `
        <td><strong>${icon} ${escapeHTML(r.source)}</strong></td>
        <td>${escapeHTML(r.author || "user")}</td>
        <td>${escapeHTML(r.text || "")}</td>
        <td class="mono">${escapeHTML(r.cleaned_text || "-")}</td>
        <td><span class="badge-sentiment ${sentCls}">${r.sentiment || "Neutral"}</span></td>
        <td style="text-transform: capitalize;">${emoIcon} ${r.dominant_emotion || "trust"}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // ── Filter Buttons ───────────────────────────────────────────────
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activePlatformFilter = btn.dataset.filter;
      if (currentRunData && currentRunData.records) {
        renderRecordsTable(currentRunData.records);
      }
    });
  });

  // ── Export CSV Handler ───────────────────────────────────────────
  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const runId = currentRunData ? currentRunData.run_id : "latest";
    window.location.href = `/api/report/export_csv/${runId}`;
  });

  // ── Helper Utilities ─────────────────────────────────────────────
  function setLoading(on) {
    btnRun.disabled = on;
    btnRun.querySelector(".btn-text").hidden = on;
    btnLoader.hidden = !on;
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  function hideError() {
    errorBox.hidden = true;
  }

  function capitalize(s) {
    if (!s) return "";
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  function escapeHTML(str) {
    const div = document.createElement("div");
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
  }

  // ── Auto-Execute Default Analysis on Page Load ────────────────────
  window.addEventListener("DOMContentLoaded", () => {
    btnRun.click();
  });

})();
