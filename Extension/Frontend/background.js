/**
 * extension/background.js  v3.0
 * ==============================
 * SERVICE WORKER — coordinates between content.js and backend servers.
 *
 * TWO FEATURES:
 *
 * Feature 1 — SUMMARIZE (existing answers)
 *   content.js → SUMMARIZE → background.js
 *     Step 1: POST localhost:8000/summarize  → summary sentences
 *     Step 2: POST localhost:9001/highlight  → code/bold/italic spans per sentence
 *     Step 3: Send SUMMARY_RESULT → content.js
 *
 * Feature 2 — HIGHLIGHT_TEXTAREA (new answer being written)
 *   content.js → HIGHLIGHT_TEXTAREA → background.js
 *     Step 1: POST localhost:9001/highlight  → spans for full textarea text
 *     Step 2: Send HIGHLIGHT_RESULT → content.js
 *
 * PORTS:
 *   8000 → summarizer (CODA + MatchSum)
 *   9001 → highlighter (Code/Bold/Italic models)
 */

const SUMMARIZER_URL  = "http://localhost:8000/summarize";
const HIGHLIGHTER_URL = "http://localhost:9001/highlight";
const HEALTH_SUM_URL  = "http://localhost:8000/health";
const HEALTH_HI_URL   = "http://localhost:9001/health";

// ── Message listener ──────────────────────────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender) => {
  const tabId = sender.tab?.id;

  switch (msg.type) {

    // Feature 1: Summarize existing answers
    case "SUMMARIZE":
      handleSummarize(msg.payload, tabId);
      break;

    // Feature 2: Highlight new answer textarea text
    case "HIGHLIGHT_TEXTAREA":
      handleHighlightTextarea(msg.payload, tabId);
      break;

    // File download helper
    case "DOWNLOAD_FILE":
      chrome.downloads.download({
        url:      msg.payload.url,
        filename: msg.payload.filename
      });
      break;
  }
});

// ═══════════════════════════════════════════════════════════════════════════════
// FEATURE 1 — SUMMARIZE
// ═══════════════════════════════════════════════════════════════════════════════

async function handleSummarize(payload, tabId) {
  const { question_title, answers } = payload;
  const startTime = Date.now();

  // Process all answers in parallel
  const promises = answers.map(answer =>
    processOneAnswer(question_title, answer, tabId)
  );
  await Promise.allSettled(promises);

  sendToTab(tabId, {
    type: "ALL_DONE",
    payload: {
      total:      answers.length,
      elapsed_ms: Date.now() - startTime
    }
  });
}

async function processOneAnswer(question_title, answer, tabId) {
  try {
    console.log(`[BG] Summarizing answer ${answer.answer_id}...`);

    // ── Step 1: Summarize ────────────────────────────────────────────────────
    const sumResp = await fetch(SUMMARIZER_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        answer_id:      answer.answer_id,
        answer_no:      answer.answer_no,
        question_title: question_title,
        sentences:      answer.sentences,
        is_accepted:    answer.is_accepted,
        vote_score:     answer.vote_score
      })
    });

    if (!sumResp.ok) throw new Error(`Summarizer HTTP ${sumResp.status}`);
    const sumData = await sumResp.json();

    console.log(`[BG] answer ${answer.answer_id}: ${sumData.summary_sentences.length} sentences selected`);

    // ── Step 2: Highlight each summary sentence ──────────────────────────────
    const summary_with_highlights = [];

    for (const sentence of sumData.summary_sentences) {
      console.log(`[BG] Highlighting: "${sentence.substring(0, 60)}..."`);

      try {
        const hlResp = await fetch(HIGHLIGHTER_URL, {
          method:  "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: sentence })
        });

        if (!hlResp.ok) throw new Error(`Highlighter HTTP ${hlResp.status}`);
        const hlData = await hlResp.json();

        // Group spans by type for sidebar rendering
        const code_spans   = hlData.spans
          .filter(s => s.type === "code")
          .map(s => [s.start, s.end]);

        const bold_spans   = hlData.spans
          .filter(s => s.type === "bold")
          .map(s => [s.start, s.end]);

        const italic_spans = hlData.spans
          .filter(s => s.type === "italic")
          .map(s => [s.start, s.end]);

        console.log(`[BG]   → code:${code_spans.length} bold:${bold_spans.length} italic:${italic_spans.length}`);

        summary_with_highlights.push({
          text:         sentence,
          spans:        hlData.spans,       // full span objects with type+confidence
          code_spans,                        // [[start,end], ...] for code
          bold_spans,                        // [[start,end], ...] for bold
          italic_spans,                      // [[start,end], ...] for italic
          markdown:     hlData.markdown,     // reconstructed markdown string
          html:         hlData.html          // reconstructed HTML string
        });

      } catch (hlErr) {
        console.warn(`[BG] Highlight failed: ${hlErr.message}`);
        summary_with_highlights.push({
          text:         sentence,
          spans:        [],
          code_spans:   [],
          bold_spans:   [],
          italic_spans: [],
          markdown:     sentence,
          html:         `<p>${sentence}</p>`
        });
      }
    }

    // ── Step 3: Send to content.js ───────────────────────────────────────────
    sendToTab(tabId, {
      type: "SUMMARY_RESULT",
      payload: {
        answer_id:               answer.answer_id,
        answer_no:               answer.answer_no,
        is_accepted:             answer.is_accepted,
        vote_score:              answer.vote_score,
        summary_sentences:       sumData.summary_sentences,
        summary_with_highlights,
        processing_time_ms:      sumData.processing_time_ms
      }
    });

  } catch (err) {
    console.error(`[BG] Failed for answer ${answer.answer_id}: ${err.message}`);
    sendToTab(tabId, {
      type: "SUMMARY_ERROR",
      payload: {
        answer_id: answer.answer_id,
        answer_no: answer.answer_no,
        error:     err.message
      }
    });
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// FEATURE 2 — HIGHLIGHT TEXTAREA
// ═══════════════════════════════════════════════════════════════════════════════

async function handleHighlightTextarea(payload, tabId) {
  const { text } = payload;

  try {
    console.log(`[BG] Highlighting textarea (${text.length} chars)...`);

    const resp = await fetch(HIGHLIGHTER_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });

    if (!resp.ok) throw new Error(`Highlighter HTTP ${resp.status}`);
    const data = await resp.json();

    console.log(`[BG] Textarea highlight done: ${data.spans.length} spans`);

    sendToTab(tabId, {
      type: "HIGHLIGHT_RESULT",
      payload: {
        spans:    data.spans,
        markdown: data.markdown,
        html:     data.html
      }
    });

  } catch (err) {
    console.error(`[BG] Textarea highlight failed: ${err.message}`);
    sendToTab(tabId, {
      type: "HIGHLIGHT_ERROR",
      payload: { error: err.message }
    });
  }
}

// ── Helper ────────────────────────────────────────────────────────────────────
function sendToTab(tabId, message) {
  if (!tabId) return;
  chrome.tabs.sendMessage(tabId, message).catch(() => {});
}
