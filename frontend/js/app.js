/**
 * Summeriz Frontend Application Logic
 * Vanilla ES6 module-free script supporting English (LTR), MSA Arabic (RTL), and Egyptian Arabic (RTL).
 */
(function () {
  "use strict";

  const CONFIG = window.SUMMERIZ_CONFIG || { API_BASE_URL: "", REQUEST_TIMEOUT_MS: 60000 };
  const API_BASE = (CONFIG.API_BASE_URL || "").replace(/\/+$/, "");

  const LANGUAGE_PRESETS = {
    english: {
      label: "English",
      dir: "ltr",
      htmlLang: "en",
      token: "<SUM_EN>",
      maxSrcLen: 400,
      placeholder: "Paste or type an English article, news paragraph, or passage to summarize…",
      sample:
        "Renewable energy investment reached a record high this year as governments and private companies accelerated the shift away from fossil fuels. Solar and wind projects accounted for more than seventy percent of newly added electricity capacity worldwide, driven by falling battery storage costs and stricter carbon emission targets across Europe and Asia.",
    },
    arabic: {
      label: "العربية الفصحى",
      dir: "rtl",
      htmlLang: "ar",
      token: "<SUM_AR>",
      maxSrcLen: 400,
      placeholder: "الصق أو اكتب نصاً باللغة العربية الفصحى لتوليد ملخص موجز ودقيق…",
      sample:
        "أعلنت وزارة النقل اليوم عن خطة شاملة لتطوير شبكة السكك الحديدية وربط المدن الجديدة بخطوط قطارات كهربائية سريعة خلال السنوات الثلاث المقبلة. وتهدف الخطة إلى تقليل زمن الرحلات اليومية للمواطنين وخفض الانبعاثات الكربونية، بالإضافة إلى دعم حركة نقل البضائع بين الموانئ والمناطق الصناعية الكبرى.",
    },
    egyptian: {
      label: "اللهجة المصرية",
      dir: "rtl",
      htmlLang: "ar",
      token: "<SUM_EG>",
      maxSrcLen: 128,
      placeholder: "اكتب أو الصق فقرة باللهجة المصرية عشان نلخصهالك بشكل سريع وواضح…",
      sample:
        "ناس كتير دلوقتي بقت بتعتمد على الشغل الأونلاين من البيت عشان يوفروا وقت المواصلات ومصاريف التنقل اليومية، خصوصًا مع الزحمة اللي بقت موجودة طول اليوم. الموضوع ده ساعد شباب كتير يلاقوا فرص شغل مع شركات بره مصر ويحسنوا دخلهم بشكل ملحوظ.",
    },
  };

  const VARIANT_DISPLAY = {
    attention: "BiLSTM + Bahdanau Attention",
    baseline: "BiLSTM Baseline",
    attention_v2: "BiLSTM + Bahdanau Attention (v2 Experimental)",
  };

  const state = {
    language: "english",
    isLoading: false,
    activeDevice: "CPU",
    catalogByLang: {},
    lastSummary: "",
  };

  // DOM Elements
  const dom = {
    apiStatusPill: document.getElementById("api-status-pill"),
    apiStatusText: document.getElementById("api-status-text"),
    themeToggle: document.getElementById("theme-toggle"),
    langTabs: Array.from(document.querySelectorAll(".lang-tab")),
    sampleBtn: document.getElementById("sample-btn"),
    settingsToggle: document.getElementById("settings-toggle"),
    advancedPanel: document.getElementById("advanced-panel"),
    variantSelect: document.getElementById("variant-select"),
    penaltySlider: document.getElementById("penalty-slider"),
    penaltyValue: document.getElementById("penalty-value"),
    bigramCheckbox: document.getElementById("bigram-checkbox"),
    truncateCheckbox: document.getElementById("truncate-checkbox"),
    activeLangBadge: document.getElementById("active-lang-badge"),
    clearBtn: document.getElementById("clear-btn"),
    inputBody: document.getElementById("input-body"),
    sourceInput: document.getElementById("source-input"),
    wordCount: document.getElementById("word-count"),
    charCount: document.getElementById("char-count"),
    limitIndicator: document.getElementById("limit-indicator"),
    maxSrcTokens: document.getElementById("max-src-tokens"),
    summarizeBtn: document.getElementById("summarize-btn"),
    summarizeBtnLabel: document.getElementById("summarize-btn-label"),
    selectedModelPill: document.getElementById("selected-model-pill"),
    copyBtn: document.getElementById("copy-btn"),
    copyBtnText: document.getElementById("copy-btn-text"),
    warningBanner: document.getElementById("warning-banner"),
    warningText: document.getElementById("warning-text"),
    errorState: document.getElementById("error-state"),
    errorTitle: document.getElementById("error-title"),
    errorMessage: document.getElementById("error-message"),
    truncateRetryBtn: document.getElementById("truncate-retry-btn"),
    emptyState: document.getElementById("empty-state"),
    loadingState: document.getElementById("loading-state"),
    loadingCaption: document.getElementById("loading-caption"),
    resultContainer: document.getElementById("result-container"),
    summaryOutput: document.getElementById("summary-output"),
    metricTime: document.getElementById("metric-time"),
    metricTokens: document.getElementById("metric-tokens"),
    metricDevice: document.getElementById("metric-device"),
  };

  function apiUrl(path) {
    return `${API_BASE}${path}`;
  }

  /* ------------------------------------------------------------------------
     Theme Initialization
     ------------------------------------------------------------------------ */
  function initTheme() {
    const saved = localStorage.getItem("summeriz_theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.setAttribute("data-theme", saved);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.documentElement.setAttribute("data-theme", "dark");
    }

    dom.themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("summeriz_theme", next);
    });
  }

  /* ------------------------------------------------------------------------
     Backend Health & Models Discovery
     ------------------------------------------------------------------------ */
  async function syncBackendMetadata() {
    try {
      const [healthRes, modelsRes] = await Promise.all([
        fetch(apiUrl("/api/health")),
        fetch(apiUrl("/api/models")),
      ]);

      if (healthRes.ok) {
        const health = await healthRes.json();
        const dev = (health.device && health.device.active_device ? health.device.active_device : "cpu").toUpperCase();
        state.activeDevice = dev;
        dom.metricDevice.textContent = `Device: ${dev}`;

        if (health.status === "healthy") {
          dom.apiStatusPill.className = "status-pill status-online";
          dom.apiStatusText.textContent = `Ready · ${dev}`;
        } else {
          dom.apiStatusPill.className = "status-pill status-checking";
          dom.apiStatusText.textContent = `Degraded · ${dev}`;
        }
      } else {
        throw new Error("Health endpoint returned non-200");
      }

      if (modelsRes.ok) {
        const catalog = await modelsRes.json();
        if (Array.isArray(catalog.available_languages)) {
          catalog.available_languages.forEach((entry) => {
            state.catalogByLang[entry.id] = entry;
            if (LANGUAGE_PRESETS[entry.id]) {
              LANGUAGE_PRESETS[entry.id].maxSrcLen = entry.max_src_len;
              if (entry.language_token) {
                LANGUAGE_PRESETS[entry.id].token = entry.language_token;
              }
            }
          });
        }
        refreshVariantOptions();
        updateLanguageUI();
      }
    } catch (_err) {
      dom.apiStatusPill.className = "status-pill status-offline";
      dom.apiStatusText.textContent = "Backend Offline";
      dom.metricDevice.textContent = "Device: Offline";
    }
  }

  function refreshVariantOptions() {
    const langEntry = state.catalogByLang[state.language];
    const available =
      langEntry && Array.isArray(langEntry.available_variants) && langEntry.available_variants.length > 0
        ? langEntry.available_variants
        : ["attention", "baseline"];

    const previous = dom.variantSelect.value;
    dom.variantSelect.innerHTML = "";

    available.forEach((variantId) => {
      const opt = document.createElement("option");
      opt.value = variantId;
      const baseLabel = VARIANT_DISPLAY[variantId] || variantId;
      opt.textContent = variantId === "attention" ? `${baseLabel} (Default)` : baseLabel;
      dom.variantSelect.appendChild(opt);
    });

    if (available.includes(previous)) {
      dom.variantSelect.value = previous;
    } else {
      dom.variantSelect.value = available[0];
    }
    updateSelectedModelPill();
  }

  function updateSelectedModelPill() {
    const v = dom.variantSelect.value || "attention";
    dom.selectedModelPill.textContent = VARIANT_DISPLAY[v] || v;
  }

  /* ------------------------------------------------------------------------
     Language, RTL/LTR Direction & Counter Updates
     ------------------------------------------------------------------------ */
  function setLanguage(lang) {
    if (!LANGUAGE_PRESETS[lang] || state.isLoading) return;
    state.language = lang;

    dom.langTabs.forEach((tab) => {
      const isSelected = tab.dataset.lang === lang;
      tab.classList.toggle("active", isSelected);
      tab.setAttribute("aria-selected", isSelected ? "true" : "false");
    });

    refreshVariantOptions();
    updateLanguageUI();
    updateCounters();
  }

  function updateLanguageUI() {
    const preset = LANGUAGE_PRESETS[state.language];
    dom.inputBody.setAttribute("dir", preset.dir);
    dom.inputBody.setAttribute("lang", preset.htmlLang);
    dom.sourceInput.setAttribute("dir", preset.dir);
    dom.sourceInput.setAttribute("lang", preset.htmlLang);
    dom.sourceInput.placeholder = preset.placeholder;

    dom.resultContainer.setAttribute("dir", preset.dir);
    dom.resultContainer.setAttribute("lang", preset.htmlLang);

    dom.activeLangBadge.textContent = preset.token;
    dom.maxSrcTokens.textContent = String(preset.maxSrcLen);
  }

  function countWords(text) {
    const trimmed = text.trim();
    if (!trimmed) return 0;
    return trimmed.split(/\s+/).length;
  }

  function updateCounters() {
    const raw = dom.sourceInput.value;
    const words = countWords(raw);
    const chars = raw.length;

    dom.wordCount.textContent = words.toLocaleString();
    dom.charCount.textContent = chars.toLocaleString();

    const hasContent = raw.trim().length > 0;
    dom.summarizeBtn.disabled = !hasContent || state.isLoading;
    dom.clearBtn.disabled = (!hasContent && !state.lastSummary) || state.isLoading;

    // Heuristic subword estimate (~1.45 subwords/word) to warn before hitting model capacity
    const maxTokens = LANGUAGE_PRESETS[state.language].maxSrcLen;
    const approxTokens = words > 0 ? Math.ceil(words * 1.45) + 2 : 0;

    dom.limitIndicator.classList.remove("limit-ok", "limit-warn", "limit-over");
    if (approxTokens > maxTokens) {
      dom.limitIndicator.classList.add("limit-over");
    } else if (approxTokens > Math.floor(maxTokens * 0.82)) {
      dom.limitIndicator.classList.add("limit-warn");
    } else {
      dom.limitIndicator.classList.add("limit-ok");
    }
  }

  /* ------------------------------------------------------------------------
     Output Panel View Transitions
     ------------------------------------------------------------------------ */
  function showOutputState(mode) {
    dom.emptyState.hidden = mode !== "empty";
    dom.loadingState.hidden = mode !== "loading";
    dom.errorState.hidden = mode !== "error";
    dom.resultContainer.hidden = mode !== "result";

    if (mode !== "result") {
      dom.warningBanner.hidden = true;
      dom.copyBtn.disabled = true;
    }
  }

  function setLoadingUI(loading) {
    state.isLoading = loading;
    dom.summarizeBtn.classList.toggle("is-loading", loading);
    dom.summarizeBtnLabel.textContent = loading ? "Summarizing…" : "Summarize";
    dom.summarizeBtn.disabled = loading || dom.sourceInput.value.trim().length === 0;
    dom.clearBtn.disabled = loading || (!dom.sourceInput.value.trim() && !state.lastSummary);
    dom.sampleBtn.disabled = loading;
    dom.langTabs.forEach((tab) => {
      tab.disabled = loading;
    });

    if (loading) {
      const preset = LANGUAGE_PRESETS[state.language];
      dom.loadingCaption.textContent = `Generating ${preset.label} summary with ${VARIANT_DISPLAY[dom.variantSelect.value] || "Seq2Seq"}…`;
      showOutputState("loading");
    }
  }

  /* ------------------------------------------------------------------------
     Summarization API Execution
     ------------------------------------------------------------------------ */
  async function runSummarization(overrideTruncate = null) {
    if (state.isLoading) return;
    const text = dom.sourceInput.value;
    if (!text || !text.trim()) return;

    const allowTruncation =
      overrideTruncate !== null ? Boolean(overrideTruncate) : Boolean(dom.truncateCheckbox.checked);

    const payload = {
      text: text,
      language: state.language,
      variant: dom.variantSelect.value || "attention",
      repetition_penalty: parseFloat(dom.penaltySlider.value) || 1.35,
      no_repeat_bigram: Boolean(dom.bigramCheckbox.checked),
      allow_truncation: allowTruncation,
    };

    setLoadingUI(true);
    dom.truncateRetryBtn.hidden = true;

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), CONFIG.REQUEST_TIMEOUT_MS || 60000);

    try {
      const response = await fetch(apiUrl("/api/summarize"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const data = await response.json().catch(() => null);

      if (!response.ok || !data || data.success === false) {
        const errObj = data && data.error ? data.error : {};
        const code = errObj.code || `HTTP_${response.status}`;
        const message =
          errObj.message ||
          "The server could not process this summarization request. Please check your input and try again.";

        dom.errorTitle.textContent =
          code === "INPUT_TOO_LONG" ? "Input exceeds model token limit" : "Summarization failed";
        dom.errorMessage.textContent = message;
        dom.truncateRetryBtn.hidden = code !== "INPUT_TOO_LONG";
        showOutputState("error");
        return;
      }

      // Render summary result with proper language direction
      const preset = LANGUAGE_PRESETS[data.language] || LANGUAGE_PRESETS[state.language];
      dom.resultContainer.setAttribute("dir", preset.dir);
      dom.resultContainer.setAttribute("lang", preset.htmlLang);

      state.lastSummary = data.summary || "";
      dom.summaryOutput.textContent = state.lastSummary;
      dom.selectedModelPill.textContent = data.model || VARIANT_DISPLAY[payload.variant];
      dom.metricTime.textContent = `${Number(data.processing_time_ms).toFixed(1)} ms`;
      dom.metricTokens.textContent = `Tokens: ${data.input_tokens} → ${data.summary_tokens}`;
      dom.metricDevice.textContent = `Device: ${state.activeDevice}`;

      if (data.truncated && data.warning) {
        dom.warningText.textContent = data.warning;
        dom.warningBanner.hidden = false;
      } else {
        dom.warningBanner.hidden = true;
      }

      showOutputState("result");
      dom.copyBtn.disabled = !state.lastSummary;

      // Mark status online if previously degraded/offline
      dom.apiStatusPill.className = "status-pill status-online";
      dom.apiStatusText.textContent = `Ready · ${state.activeDevice}`;
    } catch (err) {
      dom.errorTitle.textContent =
        err && err.name === "AbortError" ? "Request timed out" : "Connection error";
      dom.errorMessage.textContent =
        err && err.name === "AbortError"
          ? "Inference took longer than expected (the backend may be waking up from cold start). Please try again."
          : "Could not reach the Summeriz backend API. Ensure the FastAPI server is running.";
      dom.truncateRetryBtn.hidden = true;
      showOutputState("error");
    } finally {
      clearTimeout(timeoutId);
      setLoadingUI(false);
      updateCounters();
    }
  }

  /* ------------------------------------------------------------------------
     Copy & Clear Actions
     ------------------------------------------------------------------------ */
  async function copySummary() {
    if (!state.lastSummary) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(state.lastSummary);
      } else {
        const temp = document.createElement("textarea");
        temp.value = state.lastSummary;
        temp.style.position = "fixed";
        temp.style.opacity = "0";
        document.body.appendChild(temp);
        temp.select();
        document.execCommand("copy");
        document.body.removeChild(temp);
      }
      dom.copyBtn.classList.add("copied");
      dom.copyBtnText.textContent = "Copied";
      setTimeout(() => {
        dom.copyBtn.classList.remove("copied");
        dom.copyBtnText.textContent = "Copy";
      }, 1800);
    } catch (_e) {
      dom.copyBtnText.textContent = "Failed";
      setTimeout(() => {
        dom.copyBtnText.textContent = "Copy";
      }, 1500);
    }
  }

  function resetWorkspace() {
    if (state.isLoading) return;
    dom.sourceInput.value = "";
    state.lastSummary = "";
    dom.summaryOutput.textContent = "";
    dom.metricTime.textContent = "— ms";
    dom.metricTokens.textContent = "Tokens: —";
    showOutputState("empty");
    updateCounters();
    dom.sourceInput.focus();
  }

  /* ------------------------------------------------------------------------
     Event Listeners
     ------------------------------------------------------------------------ */
  function bindEvents() {
    dom.langTabs.forEach((tab) => {
      tab.addEventListener("click", () => setLanguage(tab.dataset.lang));
    });

    dom.sampleBtn.addEventListener("click", () => {
      if (state.isLoading) return;
      const preset = LANGUAGE_PRESETS[state.language];
      dom.sourceInput.value = preset.sample;
      updateCounters();
      dom.sourceInput.focus();
    });

    dom.settingsToggle.addEventListener("click", () => {
      const willOpen = dom.advancedPanel.hidden;
      dom.advancedPanel.hidden = !willOpen;
      dom.settingsToggle.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });

    dom.variantSelect.addEventListener("change", updateSelectedModelPill);

    dom.penaltySlider.addEventListener("input", () => {
      dom.penaltyValue.textContent = Number(dom.penaltySlider.value).toFixed(2);
    });

    dom.sourceInput.addEventListener("input", updateCounters);

    dom.sourceInput.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        runSummarization();
      }
    });

    dom.summarizeBtn.addEventListener("click", () => runSummarization());

    dom.truncateRetryBtn.addEventListener("click", () => {
      dom.truncateCheckbox.checked = true;
      runSummarization(true);
    });

    dom.copyBtn.addEventListener("click", copySummary);
    dom.clearBtn.addEventListener("click", resetWorkspace);
  }

  /* ------------------------------------------------------------------------
     Bootstrap
     ------------------------------------------------------------------------ */
  initTheme();
  bindEvents();
  updateLanguageUI();
  updateCounters();
  showOutputState("empty");
  syncBackendMetadata();
})();
