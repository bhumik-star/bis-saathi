const $ = (selector) => document.querySelector(selector);
const messages = $('#messages');
const form = $('#chatForm');
const input = $('#messageInput');
const searchForm = $('#standardSearchForm');
const searchInput = $('#standardSearch');
const searchResults = $('#searchResults');
const modeGeminiBtn = $('#modeGeminiBtn');
const modeLocalBtn = $('#modeLocalBtn');
const modeActiveBadge = $('#modeActiveBadge');
const modeActiveDetail = $('#modeActiveDetail');

let sessionId = null;
let busy = false;
let currentMode = 'gemini';

const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[char]));

const safeHref = (value) => {
  try {
    const parsed = new URL(String(value), window.location.origin);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.href;
    }
    return '#';
  } catch {
    return '#';
  }
};

function setMode(mode) {
  if (mode !== 'gemini' && mode !== 'local') return;
  currentMode = mode;
  try {
    localStorage.setItem('bis_saathi_mode', mode);
  } catch {
    // localStorage might be unavailable in restricted privacy modes
  }

  if (mode === 'gemini') {
    modeGeminiBtn.classList.add('active');
    modeGeminiBtn.setAttribute('aria-checked', 'true');
    modeLocalBtn.classList.remove('active');
    modeLocalBtn.setAttribute('aria-checked', 'false');
    if (modeActiveBadge) {
      modeActiveBadge.textContent = 'Gemini mode active';
      modeActiveBadge.className = 'mode-status-badge gemini';
    }
    if (modeActiveDetail) {
      modeActiveDetail.textContent = 'Uses Gemini for query understanding, grounded strictly in retrieved local JSON records.';
    }
  } else {
    modeLocalBtn.classList.add('active');
    modeLocalBtn.setAttribute('aria-checked', 'true');
    modeGeminiBtn.classList.remove('active');
    modeGeminiBtn.setAttribute('aria-checked', 'false');
    if (modeActiveBadge) {
      modeActiveBadge.textContent = 'Local notes mode active';
      modeActiveBadge.className = 'mode-status-badge local';
    }
    if (modeActiveDetail) {
      modeActiveDetail.textContent = 'Answers strictly from local reference notes and imported JSON only. Zero Gemini network calls (works offline).';
    }
  }
}

window.switchMode = setMode;

function initMode() {
  try {
    const saved = localStorage.getItem('bis_saathi_mode');
    if (saved === 'gemini' || saved === 'local') {
      setMode(saved);
      return;
    }
  } catch {}

  // Check backend health to see if Gemini is configured
  fetch('/api/health')
    .then((res) => res.json())
    .then((data) => {
      if (data && data.llm_configured) {
        setMode('gemini');
      } else {
        setMode('local');
      }
    })
    .catch(() => {
      setMode('local');
    });
}

function addUserMessage(text) {
  const row = document.createElement('div');
  row.className = 'message user message-arrive';
  row.innerHTML = `<div class="bubble"><p>${escapeHtml(text)}</p></div>`;
  messages.append(row);
  messages.scrollTop = messages.scrollHeight;
}

function addAssistantMessage(data) {
  const row = document.createElement('div');
  row.className = 'message assistant message-arrive';

  const links = (data.citations || []).map((citation) => {
    const conflictTag = citation.has_conflict ? '<span class="citation-conflict">Conflicting record</span>' : '';
    const statusTag = citation.verification_status && citation.verification_status !== 'curated'
      ? `<span class="citation-status">${escapeHtml(citation.verification_status)}</span>` : '';
    const stdTag = citation.standard_number ? `<strong>${escapeHtml(citation.standard_number)}</strong> ` : '';
    return `<a class="citation" href="${escapeHtml(safeHref(citation.url))}" target="_blank" rel="noopener noreferrer">↗ ${stdTag}${escapeHtml(citation.title)} ${statusTag}${conflictTag}</a>`;
  }).join('');

  const suggestions = (data.suggested_followups || []).slice(0, 3).map((question) =>
    `<button type="button">${escapeHtml(question)}</button>`
  ).join('');

  const modeLabels = {
    gemini: 'Gemini + BIS sources',
    local_notes: 'Local notes (offline)',
    local_notes_fallback: 'Local notes (Gemini fallback)',
    extractive: 'Local notes (offline)',
    extractive_no_key: 'Local notes (no API key)',
    extractive_gemini_error: 'Local notes (Gemini fallback)',
    catalogue_candidates: 'Unverified catalogue suggestions',
    calculator: 'Local calculator',
    general_gemini: 'Gemini general answer',
    general_gemini_error: 'Gemini unavailable',
    general_unavailable: 'General answer unavailable',
    service_unavailable: 'Service unavailable',
    safety_refusal: 'Safety boundary',
    clarification: 'Clarification needed'
  };
  const mode = modeLabels[data.answer_mode] || 'Source-assisted answer';

  const interpretation = data.interpreted_question
    ? `<p class="interpreted-question">Interpreted query: ${escapeHtml(data.interpreted_question)}</p>` : '';

  const warnings = (data.warnings || []).map((w) =>
    `<div class="warning-callout"><span class="warning-icon" aria-hidden="true">⚠️</span><span>${escapeHtml(w)}</span></div>`
  ).join('');

  const fallbackSwitch = (data.provider_error && currentMode === 'gemini')
    ? `<div class="fallback-action"><span>Gemini is unavailable (${escapeHtml(data.provider_error)}).</span> <button type="button" class="btn-inline-mode" onclick="window.switchMode('local')">Switch to Local notes mode</button></div>`
    : '';

  row.innerHTML = `<div class="avatar">B</div><div class="bubble">
    <div class="bubble-label">BIS SAATHI <span>· ${escapeHtml(mode)}</span></div>
    ${interpretation}
    ${warnings ? `<div class="warnings-group">${warnings}</div>` : ''}
    <p>${escapeHtml(data.answer).replace(/\n/g, '<br>')}</p>
    ${fallbackSwitch}
    ${links ? `<div class="citations">${links}</div>` : ''}
    <div class="source-note">${escapeHtml(data.service_notice)}</div>
    ${suggestions ? `<div class="suggestions">${suggestions}</div>` : ''}
  </div>`;

  messages.append(row);
  row.querySelectorAll('.suggestions button').forEach((button) => {
    button.addEventListener('click', () => sendMessage(button.textContent));
  });
  messages.scrollTop = messages.scrollHeight;
}

async function sendMessage(text) {
  if (busy || !text.trim()) return;
  busy = true;
  addUserMessage(text.trim());
  input.value = '';

  const status = document.createElement('div');
  status.className = 'typing';
  status.textContent = currentMode === 'gemini'
    ? 'Consulting Gemini and local sources'
    : 'Searching local notes and imported records';
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  messages.append(status);
  messages.scrollTop = messages.scrollHeight;

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 40000);
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text.trim(),
        session_id: sessionId,
        mode: currentMode
      }),
      signal: controller.signal
    });
    clearTimeout(timeout);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Request failed');
    sessionId = data.session_id;
    status.remove();
    addAssistantMessage(data);
  } catch (error) {
    status.remove();
    addAssistantMessage({
      answer: error.name === 'AbortError'
        ? 'That request took too long. Please try again, or switch to Local notes mode if Gemini is experiencing delays.'
        : 'Could not complete the request. Check that the server is running, or switch to Local notes mode.',
      answer_mode: 'service_unavailable',
      citations: [],
      service_notice: 'Independent information assistant; not an official BIS service.',
      suggested_followups: ['Switch to Local notes mode'],
      warnings: [error.message || 'Network communication error']
    });
  } finally {
    busy = false;
    input.focus();
  }
}

function startOver() {
  sessionId = null;
  messages.innerHTML = `<div class="message assistant"><div class="avatar">B</div><div class="bubble">
    <div class="bubble-label">BIS SAATHI <span>· SOURCE-ASSISTED</span></div>
    <p>Namaste! I can help explore Indian Standards and BIS services using the available reference collection.</p>
    <p>Try one of the questions below, or type your own.</p>
    <div class="starter-row">
      <button class="starter" data-prompt="Is BIS certification always mandatory?">Is certification always mandatory?</button>
      <button class="starter" data-prompt="How do I find the right Indian Standard for a product?">How do I find a standard?</button>
      <button class="starter" data-prompt="What does BIS hallmarking mean?">What is hallmarking?</button>
    </div></div></div>`;
  bindStarterQuestions();
}

function bindStarterQuestions() {
  document.querySelectorAll('.starter').forEach((button) => {
    button.addEventListener('click', () => sendMessage(button.dataset.prompt));
  });
}

modeGeminiBtn.addEventListener('click', () => setMode('gemini'));
modeLocalBtn.addEventListener('click', () => setMode('local'));

form.addEventListener('submit', (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

$('#clearBtn').addEventListener('click', startOver);
bindStarterQuestions();
initMode();

searchForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = searchInput.value.trim();
  if (query.length < 2) return;
  searchResults.textContent = 'Searching the imported catalogue…';
  try {
    const response = await fetch(`/api/standards/search?q=${encodeURIComponent(query)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Search failed');
    if (!data.results.length) {
      searchResults.textContent = 'No catalogue entries matched. Try a product name, material, or IS number.';
      return;
    }
    searchResults.innerHTML = data.results.map((item) => {
      const conflictBadge = item.has_conflict ? '<span class="citation-conflict">Conflicting edition/status</span>' : '';
      return `<article class="search-result">
        <strong>${escapeHtml(item.standard_number || 'IS number unavailable')}${item.year ? `:${escapeHtml(item.year)}` : ''}</strong>
        <span>${escapeHtml(item.title)} ${conflictBadge}</span>
        <small>${escapeHtml(item.product_category)} · ${escapeHtml(item.status)}</small>
        <a href="${escapeHtml(safeHref(item.url))}" target="_blank" rel="noopener noreferrer">Open source ↗</a>
      </article>`;
    }).join('') + `<p class="search-warning">${escapeHtml(data.notice)}</p>`;
  } catch (error) {
    searchResults.textContent = `Search could not complete: ${error.message}`;
  }
});
