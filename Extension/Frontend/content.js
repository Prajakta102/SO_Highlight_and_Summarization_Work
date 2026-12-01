/**
 * extension/content.js  v3.0
 * ==========================
 * UI layer injected into every SO question page.
 *
 * TWO FEATURES:
 *
 * Feature 1 — SUMMARIZE (Σ button on sidebar)
 *   Scrapes existing SO answers → sends to background → renders summary
 *   with Code/Bold/Italic highlights in sidebar.
 *   Clicking a sentence → scrolls to it in real page + injects marks.
 *
 * Feature 2 — HIGHLIGHT TEXTAREA (✨ button near SO answer editor)
 *   Reads text from SO answer textarea → sends to highlighter backend
 *   → shows suggestion panel with Accept/Reject per span
 *   → applies accepted markup back into textarea
 */

const SIDEBAR_ID = "so-summarizer-sidebar";
const TOGGLE_ID  = "so-summarizer-toggle";

// ── Colour mapping per highlight type ────────────────────────────────────────
const TYPE_CONFIG = {
  code:   { mark: "sos-mark-code",   label: "CODE",   colour: "#ef4444", bg: "rgba(239,68,68,0.15)"   },
  bold:   { mark: "sos-mark-bold",   label: "BOLD",   colour: "#f59e0b", bg: "rgba(245,158,11,0.15)"  },
  italic: { mark: "sos-mark-italic", label: "ITALIC", colour: "#22c55e", bg: "rgba(34,197,94,0.15)"   },
};

// ── State ─────────────────────────────────────────────────────────────────────
let scrapedAnswers   = {};   // { answer_id: DOM node }
let highlightStore   = {};   // { answer_id: [{text, spans, ...}] }
let textareaPanelOpen = false;

// ══════════════════════════════════════════════════════════════════════════════
// INIT
// ══════════════════════════════════════════════════════════════════════════════
(function init() {
  if (document.getElementById(SIDEBAR_ID)) return;
  buildToggleButton();
  buildSidebar();
  injectTextareaButton();
  listenFromBackground();
  observeEditorAppearance();   // inject button when editor opens dynamically
})();

// ══════════════════════════════════════════════════════════════════════════════
// FEATURE 1 — SIDEBAR (Summarize + Highlight existing answers)
// ══════════════════════════════════════════════════════════════════════════════

// ── Toggle button ─────────────────────────────────────────────────────────────
function buildToggleButton() {
  const btn = document.createElement("button");
  btn.id        = TOGGLE_ID;
  btn.innerHTML = `<span class="sos-btn-icon">∑</span>
                   <span class="sos-btn-label">Summarize</span>`;
  btn.addEventListener("click", onToggleClick);
  document.body.appendChild(btn);
}

// ── Sidebar shell ─────────────────────────────────────────────────────────────
function buildSidebar() {
  const el = document.createElement("div");
  el.id = SIDEBAR_ID;
  el.innerHTML = `
    <div class="sos-header">
      <div class="sos-header-left">
        <span class="sos-logo">∑</span>
        <div>
          <div class="sos-title">SO Summarizer</div>
          <div class="sos-subtitle">CODA · Code/Bold/Italic Highlights</div>
        </div>
      </div>
      <div class="sos-header-actions">
        <button class="sos-icon-btn" id="sos-refresh-btn" title="Re-summarize">↺</button>
        <button class="sos-icon-btn" id="sos-close-btn"   title="Close">✕</button>
      </div>
    </div>

    <div class="sos-question-strip" id="sos-question-strip"></div>

    <div class="sos-legend" id="sos-legend" style="display:none">
      <span class="sos-legend-item" style="color:#ef4444">■ Code</span>
      <span class="sos-legend-item" style="color:#f59e0b">■ Bold</span>
      <span class="sos-legend-item" style="color:#22c55e">■ Italic</span>
    </div>

    <div class="sos-content" id="sos-content">
      <div class="sos-empty-state">
        <div class="sos-empty-icon">◎</div>
        <div class="sos-empty-title">Ready to summarize</div>
        <div class="sos-empty-sub">Click ∑ to analyse all answers on this page.</div>
      </div>
    </div>

    <div class="sos-footer" id="sos-footer" style="display:none">
      <span id="sos-footer-text"></span>
    </div>
  `;
  document.body.appendChild(el);

  document.getElementById("sos-close-btn").addEventListener("click", closeSidebar);
  document.getElementById("sos-refresh-btn").addEventListener("click", () => {
    delete document.getElementById(SIDEBAR_ID).dataset.loaded;
    startSummarization();
  });
}

// ── Open / Close ──────────────────────────────────────────────────────────────
function onToggleClick() {
  const sidebar = document.getElementById(SIDEBAR_ID);
  if (sidebar.classList.contains("sos-open")) {
    closeSidebar();
  } else {
    openSidebar();
    if (!sidebar.dataset.loaded) startSummarization();
  }
}

function openSidebar() {
  document.getElementById(SIDEBAR_ID).classList.add("sos-open");
  document.getElementById(TOGGLE_ID).classList.add("sos-btn-active");
  document.body.classList.add("sos-body-shift");
}

function closeSidebar() {
  document.getElementById(SIDEBAR_ID).classList.remove("sos-open");
  document.getElementById(TOGGLE_ID).classList.remove("sos-btn-active");
  document.body.classList.remove("sos-body-shift");
  clearPageHighlights();
}

// ── Scrape SO answers ─────────────────────────────────────────────────────────
function scrapeAnswers() {
  const titleEl        = document.querySelector("#question-header h1");
  const question_title = titleEl ? titleEl.innerText.trim() : document.title;
  const answers        = [];

  document.querySelectorAll(".answer").forEach((node, idx) => {
    const answer_id   = node.getAttribute("data-answerid") || `ans_${idx + 1}`;
    const is_accepted = node.classList.contains("accepted-answer");
    const voteEl      = node.querySelector(".js-vote-count");
    const vote_score  = voteEl
      ? parseInt(voteEl.getAttribute("data-value") || voteEl.innerText, 10) || 0
      : 0;

    const bodyEl    = node.querySelector(".js-post-body, .post-body, .answercell .s-prose");
    const sentences = [];

    if (bodyEl) {
      const clone = bodyEl.cloneNode(true);
      clone.querySelectorAll("pre").forEach(p => p.remove());
      const raw = clone.innerText.trim();
      raw.split(/(?<=[.!?])\s+(?=[A-Z])/)
         .map(s => s.replace(/\n+/g, " ").trim())
         .filter(s => s.length > 15)
         .forEach(s => sentences.push(s));
    }

    answers.push({ answer_id, answer_no: idx + 1, is_accepted, vote_score, sentences });
  });

  return { question_title, answers };
}

// ── Start summarization ───────────────────────────────────────────────────────
function startSummarization() {
  const content  = document.getElementById("sos-content");
  const strip    = document.getElementById("sos-question-strip");
  const legend   = document.getElementById("sos-legend");
  const { question_title, answers } = scrapeAnswers();

  document.querySelectorAll(".answer").forEach(node => {
    scrapedAnswers[node.getAttribute("data-answerid")] = node;
  });

  strip.textContent   = question_title;
  strip.style.display = "block";
  legend.style.display = "none";

  content.innerHTML = answers.map(skeletonCard).join("");

  chrome.runtime.sendMessage({
    type:    "SUMMARIZE",
    payload: { question_title, answers }
  });
}

// ── Listen for results ────────────────────────────────────────────────────────
function listenFromBackground() {
  chrome.runtime.onMessage.addListener((msg) => {
    switch (msg.type) {
      case "SUMMARY_RESULT":    renderCard(msg.payload);          break;
      case "SUMMARY_ERROR":     renderError(msg.payload);         break;
      case "ALL_DONE":          showFooter(msg.payload);          break;
      case "HIGHLIGHT_RESULT":  renderTextareaPanel(msg.payload); break;
      case "HIGHLIGHT_ERROR":   renderTextareaError(msg.payload); break;
      case "TRIGGER_SUMMARIZE":
        openSidebar();
        if (!document.getElementById(SIDEBAR_ID)?.dataset.loaded) startSummarization();
        break;
    }
  });
}

// ── Skeleton card ─────────────────────────────────────────────────────────────
function skeletonCard(answer) {
  return `
    <div class="sos-card sos-card-loading" id="sos-card-${answer.answer_id}">
      <div class="sos-card-header">
        <span class="sos-ans-no">Answer ${answer.answer_no}</span>
      </div>
      <div class="sos-skeleton-line" style="width:90%"></div>
      <div class="sos-skeleton-line" style="width:70%"></div>
      <div class="sos-skeleton-line" style="width:80%"></div>
      <div class="sos-spinner-wrap"><div class="sos-spinner"></div></div>
    </div>
  `;
}

// ── Render finished card ──────────────────────────────────────────────────────
function renderCard(payload) {
  const {
    answer_id, answer_no, is_accepted, vote_score,
    summary_sentences       = [],
    summary_with_highlights = [],
    processing_time_ms      = 0
  } = payload;

  const card = document.getElementById(`sos-card-${answer_id}`);
  if (!card) return;
  card.classList.remove("sos-card-loading");

  // Build item list
  let items = [];
  if (summary_with_highlights.length > 0) {
    items = summary_with_highlights;
  } else if (summary_sentences.length > 0) {
    items = summary_sentences.map(text => ({
      text, spans: [], code_spans: [], bold_spans: [], italic_spans: [],
      markdown: text, html: `<p>${text}</p>`
    }));
  }

  highlightStore[answer_id] = items;

  // Show legend once we have results
  document.getElementById("sos-legend").style.display = "flex";

  const badge = is_accepted
    ? `<span class="sos-badge sos-badge-accepted">✓ Accepted</span>`
    : `<span class="sos-badge sos-badge-votes">▲ ${vote_score}</span>`;

  // Count total spans for this answer
  const totalSpans = items.reduce((acc, i) => acc + (i.spans?.length || 0), 0);
  const spanBadge  = totalSpans > 0
    ? `<span class="sos-badge sos-badge-spans">${totalSpans} highlights</span>`
    : "";

  // Build sentence rows with colour-coded marks
  const rows = items.map((item, i) => {
    const hasHighlights = (item.spans?.length || 0) > 0;
    return `
      <div class="sos-sentence${hasHighlights ? " sos-sentence-highlighted" : ""}"
           data-id="${answer_id}" data-idx="${i}"
           title="Click to scroll to this sentence in the answer">
        <span class="sos-dot"></span>
        <span class="sos-sentence-text">${buildMarkedText(item)}</span>
      </div>
    `;
  }).join("");

  const empty = items.length === 0
    ? `<div class="sos-no-summary">No key sentences extracted.</div>`
    : "";

  card.innerHTML = `
    <div class="sos-card-header">
      <span class="sos-ans-no">Answer ${answer_no}</span>
      ${badge}
      ${spanBadge}
      <span class="sos-timing">${processing_time_ms}ms</span>
    </div>
    <div class="sos-sentences">${rows}${empty}</div>
  `;

  // Click → scroll + inject page marks
  card.querySelectorAll(".sos-sentence").forEach((el, i) => {
    el.addEventListener("click", () => {
      const item = (highlightStore[answer_id] || [])[i];
      if (item) injectPageHighlight(answer_id, item);
    });
  });
}

// ── Build marked-up text for sidebar ─────────────────────────────────────────
/**
 * Takes a summary item and builds HTML with coloured marks:
 *   code   → red   mark
 *   bold   → amber mark  (bold text)
 *   italic → green mark  (italic text)
 *
 * Uses the full spans array with type field.
 */
function buildMarkedText(item) {
  const text   = item.text || "";
  const spans  = item.spans || [];

  if (spans.length === 0) return escapeHtml(text);

  // Sort by start position
  const sorted = [...spans].sort((a, b) => a.start - b.start);

  let result = "";
  let cursor = 0;

  for (const span of sorted) {
    const s    = span.start;
    const e    = span.end;
    const type = span.type || "code";
    const cfg  = TYPE_CONFIG[type] || TYPE_CONFIG.code;

    if (s > cursor) result += escapeHtml(text.slice(cursor, s));

    const spanText = escapeHtml(text.slice(s, e));
    const style    = `background:${cfg.bg};color:${cfg.colour};border-radius:3px;padding:0 3px;`;
    const extra    = type === "bold"   ? "font-weight:700;"   :
                     type === "italic" ? "font-style:italic;" : "";

    result += `<mark class="sos-mark ${cfg.mark}" style="${style}${extra}"
                     title="${cfg.label} (${(span.confidence * 100).toFixed(0)}%)"
               >${spanText}</mark>`;
    cursor = e;
  }

  if (cursor < text.length) result += escapeHtml(text.slice(cursor));
  return result;
}

// ── Error / Footer ────────────────────────────────────────────────────────────
function renderError({ answer_id, answer_no, error }) {
  const card = document.getElementById(`sos-card-${answer_id}`);
  if (!card) return;
  card.classList.remove("sos-card-loading");
  card.innerHTML = `
    <div class="sos-card-header">
      <span class="sos-ans-no">Answer ${answer_no}</span>
      <span class="sos-badge sos-badge-error">Error</span>
    </div>
    <div class="sos-error-msg">${escapeHtml(error)}</div>
  `;
}

function showFooter({ total, elapsed_ms }) {
  document.getElementById(SIDEBAR_ID).dataset.loaded = "true";
  const footer = document.getElementById("sos-footer");
  footer.style.display = "flex";
  document.getElementById("sos-footer-text").textContent =
    `${total} answers · ${(elapsed_ms / 1000).toFixed(1)}s`;
}

// ── On-page highlight injection ───────────────────────────────────────────────
function injectPageHighlight(answer_id, item) {
  clearPageHighlights();

  const answerNode = document.querySelector(`.answer[data-answerid="${answer_id}"]`);
  if (!answerNode) return;

  const bodyEl = answerNode.querySelector(".js-post-body, .post-body, .answercell .s-prose");
  if (!bodyEl) return;

  const matchKey = item.text.substring(0, 40);

  let matched = false;
  bodyEl.querySelectorAll("p, li").forEach(p => {
    if (matched) return;
    if (!p.innerText.includes(matchKey)) return;

    p.classList.add("sos-highlight");
    p.scrollIntoView({ behavior: "smooth", block: "center" });
    matched = true;

    // Inject coloured marks for ALL span types
    if (item.spans && item.spans.length > 0) {
      wrapSpansInDOM(p, item.text, item.spans);
    }
  });
}

/**
 * Walks text nodes and wraps spans with type-coloured marks.
 * Handles code/bold/italic each with different styling.
 */
function wrapSpansInDOM(paragraphEl, sentenceText, spans) {
  const walker    = document.createTreeWalker(paragraphEl, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  let node;
  while ((node = walker.nextNode())) textNodes.push(node);

  const fullText = textNodes.map(n => n.nodeValue).join("");
  const sentIdx  = fullText.indexOf(sentenceText.substring(0, 30));
  if (sentIdx === -1) return;

  const sorted     = [...spans].sort((a, b) => a.start - b.start);
  let   charOffset = 0;

  for (const textNode of textNodes) {
    const val       = textNode.nodeValue;
    const nodeStart = charOffset;
    const nodeEnd   = charOffset + val.length;

    const relevant = sorted.filter(({ start: s, end: e }) => {
      const as = sentIdx + s;
      const ae = sentIdx + e;
      return as < nodeEnd && ae > nodeStart;
    });

    if (relevant.length > 0) {
      splitTextNodeWithMarks(textNode, val, nodeStart, sentIdx, relevant);
    }

    charOffset = nodeEnd;
  }
}

function splitTextNodeWithMarks(textNode, val, nodeStart, sentIdx, spans) {
  const frag   = document.createDocumentFragment();
  let   cursor = 0;

  for (const span of spans) {
    const ls  = Math.max(0, sentIdx + span.start - nodeStart);
    const le  = Math.min(val.length, sentIdx + span.end - nodeStart);
    const cfg = TYPE_CONFIG[span.type] || TYPE_CONFIG.code;

    if (ls > cursor) frag.appendChild(document.createTextNode(val.slice(cursor, ls)));

    if (le > ls) {
      const mark       = document.createElement("mark");
      mark.className   = `sos-page-mark ${cfg.mark}-page`;
      mark.style.cssText = `
        background:${cfg.bg} !important;
        outline: 2px solid ${cfg.colour}88 !important;
        border-radius:3px; padding:0 2px;
        ${span.type === "bold"   ? "font-weight:700;" : ""}
        ${span.type === "italic" ? "font-style:italic;" : ""}
      `;
      mark.setAttribute("title", `${cfg.label} highlight`);
      mark.textContent = val.slice(ls, le);
      frag.appendChild(mark);
    }
    cursor = le;
  }

  if (cursor < val.length) frag.appendChild(document.createTextNode(val.slice(cursor)));
  textNode.parentNode.replaceChild(frag, textNode);
}

function clearPageHighlights() {
  document.querySelectorAll(".sos-highlight").forEach(el =>
    el.classList.remove("sos-highlight")
  );
  document.querySelectorAll(".sos-page-mark").forEach(mark => {
    const parent = mark.parentNode;
    if (parent) {
      parent.replaceChild(document.createTextNode(mark.textContent), mark);
      parent.normalize();
    }
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// FEATURE 2 — HIGHLIGHT TEXTAREA (new answer being typed)
// ══════════════════════════════════════════════════════════════════════════════

// ── Inject "✨ Suggest Highlights" button near SO editor ──────────────────────
function injectTextareaButton() {
  // Try common SO editor containers
  const containers = [
    ".js-editor-container",
    "#post-editor",
    ".post-editor",
    ".wmd-container"
  ];

  for (const sel of containers) {
    const el = document.querySelector(sel);
    if (el && !el.querySelector(".sos-textarea-btn")) {
      addHighlightButton(el);
      return;
    }
  }
}

function addHighlightButton(container) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "sos-textarea-btn";
  btn.textContent = "✨ Suggest Highlights";
  btn.title       = "AI will suggest Code, Bold, and Italic highlights for your answer";
  btn.addEventListener("click", onSuggestHighlightsClick);
  container.appendChild(btn);
}

// ── Watch for dynamically loaded editors (SO uses dynamic loading) ─────────────
function observeEditorAppearance() {
  const observer = new MutationObserver(() => {
    injectTextareaButton();
  });
  observer.observe(document.body, { childList: true, subtree: true });
}

// ── Button click: read textarea → send to backend ────────────────────────────
function onSuggestHighlightsClick(e) {
  e.preventDefault();

  // Find SO's answer textarea
  const textarea = document.querySelector(
    ".wmd-input, #wmd-input, textarea[name='post-text'], .js-post-body-field"
  );

  if (!textarea) {
    showTextareaError("Could not find the answer editor. Please try again.");
    return;
  }

  const text = textarea.value.trim();
  if (text.length < 30) {
    showTextareaError("Please write at least 30 characters before suggesting highlights.");
    return;
  }

  // Show loading panel
  showTextareaLoading(text);

  // Send to background.js
  chrome.runtime.sendMessage({
    type:    "HIGHLIGHT_TEXTAREA",
    payload: { text }
  });
}

// ── Textarea suggestion panel ─────────────────────────────────────────────────
function showTextareaLoading(text) {
  removeTextareaPanel();
  textareaPanelOpen = true;

  const panel = document.createElement("div");
  panel.id        = "sos-textarea-panel";
  panel.className = "sos-textarea-panel";
  panel.innerHTML = `
    <div class="sos-tp-header">
      <span class="sos-tp-title">✨ Suggest Highlights</span>
      <button type="button" class="sos-tp-close" onclick="document.getElementById('sos-textarea-panel').remove()">✕</button>
    </div>
    <div class="sos-tp-body">
      <div class="sos-tp-loading">
        <div class="sos-spinner"></div>
        <span>Analysing with Code · Bold · Italic models…</span>
      </div>
    </div>
  `;
  document.body.appendChild(panel);
}

function renderTextareaPanel(payload) {
  const panel = document.getElementById("sos-textarea-panel");
  if (!panel) return;

  const { spans = [], markdown = "", html = "" } = payload;

  if (spans.length === 0) {
    panel.querySelector(".sos-tp-body").innerHTML = `
      <div class="sos-tp-empty">No highlights suggested for this text.</div>
    `;
    return;
  }

  // Group spans by type
  const byType = { code: [], bold: [], italic: [] };
  spans.forEach(sp => {
    if (byType[sp.type]) byType[sp.type].push(sp);
  });

  // Build suggestion rows
  const buildRows = (typeSpans, type) => {
    if (typeSpans.length === 0) return "";
    const cfg = TYPE_CONFIG[type];
    return typeSpans.map((sp, i) => `
      <div class="sos-tp-span" data-type="${type}" data-start="${sp.start}" data-end="${sp.end}"
           data-idx="${type}_${i}" style="border-left:3px solid ${cfg.colour}">
        <span class="sos-tp-span-label" style="color:${cfg.colour}">${cfg.label}</span>
        <span class="sos-tp-span-text">${escapeHtml(sp.text)}</span>
        <span class="sos-tp-conf">${(sp.confidence * 100).toFixed(0)}%</span>
        <div class="sos-tp-actions">
          <button type="button" class="sos-tp-accept" data-idx="${type}_${i}">✓ Accept</button>
          <button type="button" class="sos-tp-reject" data-idx="${type}_${i}">✗ Reject</button>
        </div>
      </div>
    `).join("");
  };

  const allRows = [
    buildRows(byType.code,   "code"),
    buildRows(byType.bold,   "bold"),
    buildRows(byType.italic, "italic"),
  ].join("");

  panel.querySelector(".sos-tp-body").innerHTML = `
    <div class="sos-tp-summary">
      Found <strong>${spans.length}</strong> suggestions:
      ${byType.code.length   > 0 ? `<span style="color:#ef4444">Code×${byType.code.length}</span>`   : ""}
      ${byType.bold.length   > 0 ? `<span style="color:#f59e0b">Bold×${byType.bold.length}</span>`   : ""}
      ${byType.italic.length > 0 ? `<span style="color:#22c55e">Italic×${byType.italic.length}</span>` : ""}
    </div>

    <div class="sos-tp-bulk-actions">
      <button type="button" class="sos-tp-accept-all">✓ Accept All</button>
      <button type="button" class="sos-tp-reject-all">✗ Reject All</button>
    </div>

    <div class="sos-tp-spans" id="sos-tp-spans">${allRows}</div>

    <div class="sos-tp-preview">
      <div class="sos-tp-preview-title">Preview — Markdown:</div>
      <div class="sos-tp-preview-text" id="sos-tp-preview">${escapeHtml(markdown)}</div>
    </div>

    <div class="sos-tp-footer-actions">
      <button type="button" class="sos-tp-apply" id="sos-tp-apply">Apply Accepted to Editor</button>
      <button type="button" class="sos-tp-copy-md" id="sos-tp-copy-md">Copy Markdown</button>
    </div>
  `;

  // Button IDs are indexed within each type, not across the whole response.
  const acceptedSet = new Set();
  const indexesByType = new Map();
  for (const span of spans) {
    const typeIndex = indexesByType.get(span.type) || 0;
    acceptedSet.add(`${span.type}_${typeIndex}`);
    indexesByType.set(span.type, typeIndex + 1);
  }
  panel.querySelectorAll(".sos-tp-span").forEach(row => {
    row.classList.add("sos-tp-span-accepted");
  });

  // Individual accept/reject
  panel.querySelectorAll(".sos-tp-accept").forEach(btn => {
    btn.addEventListener("click", () => {
      const idx  = btn.dataset.idx;
      const row  = panel.querySelector(`.sos-tp-span[data-idx="${idx}"]`);
      acceptedSet.add(idx);
      row?.classList.add("sos-tp-span-accepted");
      row?.classList.remove("sos-tp-span-rejected");
    });
  });

  panel.querySelectorAll(".sos-tp-reject").forEach(btn => {
    btn.addEventListener("click", () => {
      const idx  = btn.dataset.idx;
      const row  = panel.querySelector(`.sos-tp-span[data-idx="${idx}"]`);
      acceptedSet.delete(idx);
      row?.classList.add("sos-tp-span-rejected");
      row?.classList.remove("sos-tp-span-accepted");
    });
  });

  // Accept all / Reject all
  panel.querySelector(".sos-tp-accept-all")?.addEventListener("click", () => {
    panel.querySelectorAll(".sos-tp-span").forEach(row => {
      acceptedSet.add(row.dataset.idx);
      row.classList.add("sos-tp-span-accepted");
      row.classList.remove("sos-tp-span-rejected");
    });
  });

  panel.querySelector(".sos-tp-reject-all")?.addEventListener("click", () => {
    acceptedSet.clear();
    panel.querySelectorAll(".sos-tp-span").forEach(row => {
      row.classList.add("sos-tp-span-rejected");
      row.classList.remove("sos-tp-span-accepted");
    });
  });

  // Apply accepted spans to textarea
  panel.querySelector("#sos-tp-apply")?.addEventListener("click", () => {
    applySpansToTextarea(spans, acceptedSet);
  });

  // Copy markdown
  panel.querySelector("#sos-tp-copy-md")?.addEventListener("click", () => {
    navigator.clipboard.writeText(markdown).then(() => {
      const btn = panel.querySelector("#sos-tp-copy-md");
      btn.textContent = "✓ Copied!";
      setTimeout(() => { btn.textContent = "Copy Markdown"; }, 2000);
    });
  });
}

function renderTextareaError(payload) {
  const panel = document.getElementById("sos-textarea-panel");
  if (!panel) return;
  panel.querySelector(".sos-tp-body").innerHTML = `
    <div class="sos-tp-error">⚠ ${escapeHtml(payload.error)}<br>
    Is the highlight server running on port 9001?</div>
  `;
}

function showTextareaError(msg) {
  removeTextareaPanel();
  const panel = document.createElement("div");
  panel.id        = "sos-textarea-panel";
  panel.className = "sos-textarea-panel";
  panel.innerHTML = `
    <div class="sos-tp-header">
      <span class="sos-tp-title">✨ Suggest Highlights</span>
      <button type="button" class="sos-tp-close" onclick="this.closest('#sos-textarea-panel').remove()">✕</button>
    </div>
    <div class="sos-tp-body">
      <div class="sos-tp-error">${escapeHtml(msg)}</div>
    </div>
  `;
  document.body.appendChild(panel);
}

function removeTextareaPanel() {
  document.getElementById("sos-textarea-panel")?.remove();
  textareaPanelOpen = false;
}

// ── Apply accepted spans to SO textarea ──────────────────────────────────────
/**
 * Rebuilds textarea content inserting markdown markup for accepted spans.
 * Rejected spans are left as plain text.
 * Processes spans in reverse order to preserve character positions.
 */
function applySpansToTextarea(allSpans, acceptedSet) {
  const textarea = document.querySelector(
    ".wmd-input, #wmd-input, textarea[name='post-text'], .js-post-body-field"
  );
  if (!textarea) return;

  const MARKUP = { code: ["`","`"], bold: ["**","**"], italic: ["*","*"] };

  // Only accepted spans, sorted by start position descending
  // (reverse order so inserting markup doesn't shift positions)
  const accepted = allSpans
    .filter((sp, i) => {
      // Find matching idx
      const typeGroup = allSpans.filter(s => s.type === sp.type);
      const idxInType = typeGroup.indexOf(sp);
      return acceptedSet.has(`${sp.type}_${idxInType}`);
    })
    .sort((a, b) => b.start - a.start);   // reverse order

  let text = textarea.value;

  for (const sp of accepted) {
    const [open, close] = MARKUP[sp.type] || ["`", "`"];
    text = text.slice(0, sp.start) + open + text.slice(sp.start, sp.end) + close + text.slice(sp.end);
  }

  textarea.value = text;

  // Trigger SO's editor to update its preview
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
  textarea.dispatchEvent(new Event("change", { bubbles: true }));

  // Close panel
  removeTextareaPanel();
  textarea.focus();
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
