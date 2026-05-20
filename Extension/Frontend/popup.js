// extension/popup.js
// ==================
// Extracted from popup.html to comply with Chrome MV3 CSP.
// All logic that was inside <script>...</script> in popup.html goes here.

const SUM_URL = "http://localhost:8000";
const HI_URL  = "http://localhost:9001";

async function ping(url) {
    try {
        const r = await fetch(`${url}/health`, {
            signal: AbortSignal.timeout(2500)
        });
        if (!r.ok) return { ok: false, data: null };
        const data = await r.json().catch(() => null);
        return { ok: true, data };
    } catch {
        return { ok: false, data: null };
    }
}

function setStatus(dotId, textId, ok, text) {
    const dot = document.getElementById(dotId);
    dot.className = "dot " + (ok ? "ok" : "err");
    document.getElementById(textId).textContent = text;
}

function renderModels(data) {
    const section = document.getElementById("models-section");
    const grid    = document.getElementById("model-grid");
    const models  = data?.models_loaded || [];

    if (models.length === 0) {
        section.style.display = "none";
        return;
    }

    const NAMES = {
        code   : "Code",
        bold   : "Bold",
        italic : "Italic",
        summary: "Summary"
    };

    grid.innerHTML = models.map(m => `
        <div class="model-badge ready">
            <span class="m-name">${NAMES[m] || m}</span>
            <span class="m-check">✓</span>
        </div>
    `).join("");

    section.style.display = "block";
}

async function init() {
    // Check both servers in parallel
    const [sum, hi] = await Promise.all([
        ping(SUM_URL),
        ping(HI_URL)
    ]);

    setStatus(
        "d-sum", "s-sum", sum.ok,
        sum.ok ? "Summarizer ready" : "Summarizer offline — start port 8000"
    );

    setStatus(
        "d-hi", "s-hi", hi.ok,
        hi.ok ? "Highlighter ready" : "Highlighter offline — start port 9001"
    );

    // Show model badges if highlighter is up
    if (hi.ok && hi.data) {
        renderModels(hi.data);
    }

    // Summarize button — only works if summarizer is up
    const btnSum = document.getElementById("btn-summarize");
    if (sum.ok) {
        btnSum.disabled = false;
        btnSum.addEventListener("click", async () => {
            const [tab] = await chrome.tabs.query({
                active: true, currentWindow: true
            });
            chrome.tabs.sendMessage(tab.id, { type: "TRIGGER_SUMMARIZE" });
            window.close();
        });
    }

    // Highlight textarea button — works independently
    const btnHi = document.getElementById("btn-highlight");
    btnHi.addEventListener("click", async () => {
        if (!hi.ok) {
            document.getElementById("footer-text").textContent =
                "⚠ Highlighter not running on port 9001";
            return;
        }
        const [tab] = await chrome.tabs.query({
            active: true, currentWindow: true
        });
        chrome.tabs.sendMessage(tab.id, { type: "TRIGGER_HIGHLIGHT_TEXTAREA" });
        window.close();
    });

    // Footer status text
    const bothOk  = sum.ok && hi.ok;
    const sumOnly = sum.ok && !hi.ok;
    const hiOnly  = !sum.ok && hi.ok;

    document.getElementById("footer-text").textContent =
        bothOk  ? "All systems ready ✓"                        :
        sumOnly ? "Summarizer only — highlights unavailable"   :
        hiOnly  ? "Highlighter only — summaries unavailable"   :
                  "Both servers offline";
}

// Run when DOM is ready
document.addEventListener("DOMContentLoaded", init);