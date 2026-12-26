(() => {
  const MAX_BYTES = 25 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = new Set([
    "pdf",
    "png",
    "jpg",
    "jpeg",
    "tif",
    "tiff",
    "bmp",
    "webp",
  ]);
  const configuredApi = (window.DOCUSENSE_API_URL || "").trim().replace(/\/$/, "");
  const API_BASE = configuredApi ||
    (window.location.protocol === "file:" ? "http://127.0.0.1:8000" : window.location.origin);
  const CLASSIFIER_ID = "Xenova/nli-deberta-v3-xsmall";
  const DOCUMENT_TYPES = [
    "invoice",
    "receipt",
    "contract or legal agreement",
    "business form",
    "business report",
    "letter or business correspondence",
    "identity document",
    "bank or financial statement",
    "purchase order",
    "resume or curriculum vitae",
    "other document",
  ];
  let classifierPromise;
  const $ = (selector) => document.querySelector(selector);
  const state = {
    files: [],
    results: [],
    processing: false,
    apiAvailable: false,
  };
  const fileIds = new WeakMap();
  let nextId = 1;
  let toastTimer;

  function formatSize(bytes) {
    return bytes >= 1024 * 1024
      ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
      : `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function safeId(file) {
    if (!fileIds.has(file)) fileIds.set(file, nextId++);
    return fileIds.get(file);
  }

  function showToast(message) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 2600);
  }

  function setApiStatus(available, message) {
    state.apiAvailable = available;
    $("#apiDot").className = `status-dot ${available ? "online" : "offline"}`;
    $("#apiLabel").textContent = message;
    updateQueue();
  }

  async function checkApi() {
    setApiStatus(false, "Preparing document processing engine…");
    const attempts = 24;
    let lastFailure = "The address may be incorrect or the service may be unreachable.";
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      try {
        const response = await fetch(`${API_BASE}/api/health`, {
          cache: "no-store",
          signal: AbortSignal.timeout(12000),
        });
        if (!response.ok) throw new Error(`Health check returned HTTP ${response.status}.`);
        setApiStatus(true, "Processor connected");
        return;
      } catch (error) {
        lastFailure = error.name === "TimeoutError"
          ? "The health check timed out."
          : error.message === "Failed to fetch"
            ? "The browser could not connect. Check the API URL and the backend's CORS settings."
            : error.message || lastFailure;
        if (attempt + 1 < attempts) {
          setApiStatus(false, `Waking document processor… (${attempt + 1}/${attempts})`);
          await new Promise((resolve) => setTimeout(resolve, 5000));
        }
      }
    }
    setApiStatus(false, `Processor is offline — ${lastFailure} Retrying soon.`);
    setTimeout(checkApi, 30000);
  }

  async function classifyInBrowser(text) {
    if (!text.trim())
      return { label: "Unclassified", score: 0, alternatives: [] };
    if (!classifierPromise)
      classifierPromise =
        import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2").then(
          ({ pipeline, env }) => {
            env.allowLocalModels = false;
            return pipeline("zero-shot-classification", CLASSIFIER_ID, {
              dtype: "q8",
            });
          },
        );
    const classifier = await classifierPromise;
    const output = await classifier(
      text.replace(/\s+/g, " ").slice(0, 6000),
      DOCUMENT_TYPES,
      { hypothesis_template: "This document is a {}.", multi_label: false },
    );
    const alternatives = output.labels.slice(0, 5).map((label, index) => ({
      label: label.replace(/\b\w/g, (letter) => letter.toUpperCase()),
      score: output.scores[index],
    }));
    return {
      label: alternatives[0]?.label || "Unclassified",
      score: alternatives[0]?.score || 0,
      alternatives,
    };
  }

  function showError(message) {
    const banner = $("#errorBanner");
    banner.textContent = message;
    banner.hidden = false;
  }

  function clearError() {
    $("#errorBanner").textContent = "";
    $("#errorBanner").hidden = true;
  }

  function updateQueue() {
    const queue = $("#fileQueue");
    const queuedFiles = state.files;
    $("#queueCount").textContent =
      `${queuedFiles.length} ${queuedFiles.length === 1 ? "file" : "files"}`;
    $("#processButton").disabled =
      !queuedFiles.length || state.processing || !state.apiAvailable;
    $("#readyDot").className =
      `status-dot ${state.processing ? "busy" : state.apiAvailable ? "online" : "offline"}`;
    $("#readyLabel").textContent = state.processing
      ? "Processing document…"
      : !state.apiAvailable
        ? "Processor is offline"
        : queuedFiles.length
          ? `${queuedFiles.length} file${queuedFiles.length === 1 ? "" : "s"} ready`
          : "Waiting for files";
    if (!queuedFiles.length) {
      queue.innerHTML =
        '<div class="queue-empty">Your selected files will appear here.</div>';
      return;
    }
    queue.replaceChildren(
      ...queuedFiles.map((entry) => {
        const row = document.createElement("div");
        row.className = "queue-row";
        const ext = entry.file.name.split(".").pop().toUpperCase().slice(0, 4);
        const glyph = document.createElement("span");
        glyph.className = "file-glyph";
        glyph.textContent = ext;
        const info = document.createElement("div");
        info.className = "queue-info";
        const name = document.createElement("div");
        name.className = "queue-name";
        name.textContent = entry.file.name;
        name.title = entry.file.name;
        const meta = document.createElement("div");
        meta.className = "queue-meta";
        meta.textContent = `${formatSize(entry.file.size)} · ${entry.file.type || ext}`;
        info.append(name, meta);
        const status = document.createElement("span");
        status.className = "queue-state";
        status.textContent =
          entry.status === "processing"
            ? "Processing…"
            : entry.status === "failed"
              ? "Failed"
              : "Ready";
        if (entry.status === "failed") status.style.color = "#a45347";
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "remove-file";
        remove.setAttribute("aria-label", `Remove ${entry.file.name}`);
        remove.textContent = "×";
        remove.disabled = state.processing;
        remove.addEventListener("click", () => {
          state.files = state.files.filter((item) => item.id !== entry.id);
          updateQueue();
        });
        row.append(glyph, info, status, remove);
        return row;
      }),
    );
  }

  function addFiles(fileList) {
    clearError();
    const candidates = [...fileList];
    const accepted = [];
    const rejected = [];
    for (const file of candidates) {
      const ext = file.name.split(".").pop().toLowerCase();
      if (!ALLOWED_EXTENSIONS.has(ext))
        rejected.push(`${file.name}: unsupported file type`);
      else if (file.size > MAX_BYTES)
        rejected.push(`${file.name}: larger than 25 MB`);
      else if (
        state.files.some(
          (entry) =>
            entry.file.name === file.name && entry.file.size === file.size,
        )
      )
        continue;
      else accepted.push({ id: safeId(file), file, status: "ready" });
    }
    state.files.push(...accepted);
    if (rejected.length) showError(rejected.slice(0, 3).join(" · "));
    if (accepted.length)
      showToast(
        `${accepted.length} file${accepted.length === 1 ? "" : "s"} added`,
      );
    updateQueue();
  }

  function updatePipeline(ocr, classification) {
    const set = (selector, status) => {
      const element = $(selector);
      element.className = `step-check ${status}`;
      element.textContent =
        status === "done" ? "✓" : status === "running" ? "◌" : "○";
    };
    set("#ocrStatus", ocr);
    set("#classifyStatus", classification);
  }

  async function processQueue() {
    if (state.processing || !state.files.length || !state.apiAvailable) return;
    clearError();
    state.processing = true;
    $("#processButton span").textContent = "Processing…";
    updatePipeline("running", "");
    updateQueue();
    let completed = 0;
    let lastError = "";

    for (const entry of [...state.files]) {
      entry.status = "processing";
      updateQueue();
      try {
        const body = new FormData();
        body.append("file", entry.file, entry.file.name);
        const response = await fetch(`${API_BASE}/api/process`, {
          method: "POST",
          body,
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok)
          throw new Error(
            payload.detail || `Processing failed (${response.status}).`,
          );
        $("#classifyStatus").className = "step-check running";
        $("#classifyStatus").textContent = "◌";
        payload.classification = await classifyInBrowser(payload.text || "");
        state.results.unshift(payload);
        state.files = state.files.filter((item) => item.id !== entry.id);
        completed += 1;
        $("#resultsPanel").hidden = false;
        updateStats();
        renderResults();
        updatePipeline("done", "running");
      } catch (error) {
        entry.status = "failed";
        lastError = `${entry.file.name}: ${error.message || "Could not process this file."}`;
      }
      updateQueue();
    }

    state.processing = false;
    $("#processButton span").textContent = "Process documents";
    if (completed) {
      updatePipeline("done", "done");
      showToast(`${completed} document${completed === 1 ? "" : "s"} processed`);
    } else updatePipeline("", "");
    if (lastError) showError(lastError);
    updateQueue();
  }

  function updateStats() {
    $("#statDocuments").textContent = state.results.length.toLocaleString();
    $("#statPages").textContent = state.results
      .reduce((total, item) => total + (item.page_count || 0), 0)
      .toLocaleString();
    const labels = new Set(
      state.results
        .map((item) => item.classification?.label)
        .filter((label) => label && label !== "Unclassified"),
    );
    $("#statTypes").textContent = labels.size.toLocaleString();
  }

  function scorePercent(score) {
    return `${Math.round((Number(score) || 0) * 100)}%`;
  }

  function renderResults() {
    const list = $("#resultsList");
    list.replaceChildren(
      ...state.results.map((result) => {
        const card = document.createElement("details");
        card.className = "result-card";
        const summary = document.createElement("summary");
        summary.className = "result-summary";
        const glyph = document.createElement("span");
        glyph.className = "result-file-glyph";
        glyph.textContent = result.filename
          .split(".")
          .pop()
          .toUpperCase()
          .slice(0, 4);
        const heading = document.createElement("span");
        heading.className = "result-heading";
        const name = document.createElement("span");
        name.className = "result-name";
        name.textContent = result.filename;
        const sub = document.createElement("span");
        sub.className = "result-subtitle";
        sub.textContent = `${result.page_count} ${result.page_count === 1 ? "page" : "pages"} · ${result.text_block_count} layout blocks`;
        heading.append(name, sub);
        const classification = document.createElement("span");
        classification.className = `classification-pill${result.classification?.score < 0.35 ? " low" : ""}`;
        classification.textContent = `${result.classification?.label || "Unclassified"} · ${scorePercent(result.classification?.score)}`;
        summary.append(glyph, heading, classification);

        const body = document.createElement("div");
        body.className = "result-body";
        const meta = document.createElement("div");
        meta.className = "result-meta";
        const confidence = document.createElement("span");
        confidence.className = "result-chip";
        confidence.textContent =
          result.ocr_confidence == null
            ? "Embedded PDF text"
            : `OCR confidence ${scorePercent(result.ocr_confidence)}`;
        const blockCount = document.createElement("span");
        blockCount.className = "result-chip";
        blockCount.textContent = `${result.text_block_count} recognized text blocks`;
        meta.append(confidence, blockCount);
        body.append(meta);

        if (result.classification?.alternatives?.length) {
          const alternatives = document.createElement("div");
          alternatives.className = "class-scores";
          result.classification.alternatives.forEach((item) => {
            const chip = document.createElement("span");
            chip.className = "class-score";
            chip.textContent = `${item.label} ${scorePercent(item.score)}`;
            alternatives.append(chip);
          });
          body.append(alternatives);
        }

        const pageGroups = new Map();
        (result.layout || []).forEach((block) => {
          if (!pageGroups.has(block.page)) pageGroups.set(block.page, []);
          pageGroups.get(block.page).push(block);
        });
        const pages = document.createElement("div");
        pages.className = "layout-pages";
        if (!pageGroups.size) {
          const empty = document.createElement("div");
          empty.className = "layout-empty";
          empty.textContent = "No readable text was detected in this document.";
          pages.append(empty);
        }
        for (const [pageNumber, blocks] of pageGroups) {
          const page = document.createElement("section");
          page.className = "layout-page";
          const pageTitle = document.createElement("div");
          pageTitle.className = "layout-page-title";
          const pageLabel = document.createElement("span");
          pageLabel.textContent = `Page ${pageNumber}`;
          const pageHint = document.createElement("small");
          pageHint.textContent = "Position · type · recognized content";
          pageTitle.append(pageLabel, pageHint);
          page.append(pageTitle);
          blocks.forEach((block) => {
            const row = document.createElement("div");
            row.className = "layout-block";
            const kind = document.createElement("span");
            kind.className = "block-kind";
            kind.textContent = block.kind || "Text";
            const text = document.createElement("span");
            text.className = "block-text";
            text.textContent = block.text;
            const box = block.bbox || [0, 0, 0, 0];
            const pageWidth = block.page_width || 1;
            const pageHeight = block.page_height || 1;
            const bounds = document.createElement("span");
            bounds.className = "block-conf";
            bounds.textContent = `${Math.round((box[0] / pageWidth) * 100)}%, ${Math.round((box[1] / pageHeight) * 100)}%`;
            bounds.title = `Position on page: x ${box[0]}, y ${box[1]}, width ${Math.max(0, box[2] - box[0])}, height ${Math.max(0, box[3] - box[1])}`;
            row.append(kind, text, bounds);
            page.append(row);
          });
          pages.append(page);
        }
        body.append(pages);
        card.append(summary, body);
        return card;
      }),
    );
    $("#resultsSummary").textContent =
      `${state.results.length} document${state.results.length === 1 ? "" : "s"} analyzed · text blocks, page positions, and classification confidence.`;
  }

  const input = $("#fileInput");
  const zone = $("#dropZone");
  $("#browseButton").addEventListener("click", (event) => {
    event.stopPropagation();
    input.click();
  });
  zone.addEventListener("click", (event) => {
    if (event.target.id !== "browseButton") input.click();
  });
  zone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", () => {
    addFiles(input.files);
    input.value = "";
  });
  ["dragenter", "dragover"].forEach((type) =>
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("drag");
    }),
  );
  ["dragleave", "drop"].forEach((type) =>
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.remove("drag");
    }),
  );
  zone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));
  $("#processButton").addEventListener("click", processQueue);
  $("#clearResults").addEventListener("click", () => {
    state.results = [];
    $("#resultsPanel").hidden = true;
    updateStats();
    renderResults();
    updatePipeline("", "");
  });
  $("#navWorkspace").addEventListener("click", () =>
    window.scrollTo({ top: 0, behavior: "smooth" }),
  );
  checkApi();
})();
