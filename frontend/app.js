/**
 * app.js — Chat with PDF Frontend Logic
 *
 * Handles:
 * - PDF upload with drag-and-drop
 * - Streaming chat with RAG backend
 * - Conversational session management
 * - Health status polling
 * - Auto-resizing textarea
 * - Message rendering with sources
 */

'use strict';

// ─── Configuration ───────────────────────────────────────────────────────────
const API_BASE = window.location.origin;
const ENDPOINTS = {
  upload: `${API_BASE}/upload`,
  chat:   `${API_BASE}/chat`,
  health: `${API_BASE}/health`,
};

// ─── State ───────────────────────────────────────────────────────────────────
const state = {
  sessionId:    `session_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
  activeDocId:  null,
  isUploading:  false,
  isQuerying:   false,
  selectedFile: null,
};

// ─── DOM References ───────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const els = {
  sidebar:         $('sidebar'),
  sidebarToggle:   $('sidebarToggle'),
  dropZone:        $('dropZone'),
  fileInput:       $('fileInput'),
  filePreview:     $('filePreview'),
  fileName:        $('fileName'),
  fileSize:        $('fileSize'),
  fileRemove:      $('fileRemove'),
  uploadBtn:       $('uploadBtn'),
  uploadStatus:    $('uploadStatus'),
  docCard:         $('docCard'),
  docName:         $('docName'),
  docChunks:       $('docChunks'),
  docId:           $('docId'),
  emptyState:      $('emptyState'),
  messagesList:    $('messagesList'),
  messagesContainer: $('messagesContainer'),
  queryInput:      $('queryInput'),
  sendBtn:         $('sendBtn'),
  charCount:       $('charCount'),
  clearBtn:        $('clearBtn'),
  chatSubtitle:    $('chatSubtitle'),
  statusDot:       $('statusDot'),
  statusLabel:     $('statusLabel'),
  statusToggle:    $('statusToggle'),
  statusDetails:   $('statusDetails'),
  statusMilvus:    $('statusMilvus'),
  statusOllama:    $('statusOllama'),
  statusEmbedding: $('statusEmbedding'),
};

// ─── Utilities ────────────────────────────────────────────────────────────────

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(date = new Date()) {
  return date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ─── Upload Logic ─────────────────────────────────────────────────────────────

function setSelectedFile(file) {
  if (!file || !file.name.toLowerCase().endsWith('.pdf')) {
    showUploadStatus('Only PDF files are accepted.', 'error');
    return;
  }
  state.selectedFile = file;
  els.fileName.textContent = file.name;
  els.fileSize.textContent = formatFileSize(file.size);
  els.filePreview.hidden = false;
  els.uploadBtn.disabled = false;
  clearUploadStatus();
}

function clearSelectedFile() {
  state.selectedFile = null;
  els.fileInput.value = '';
  els.filePreview.hidden = true;
  els.uploadBtn.disabled = true;
  clearUploadStatus();
}

function showUploadStatus(msg, type = 'info') {
  els.uploadStatus.textContent = msg;
  els.uploadStatus.className = `upload-status ${type}`;
}

function clearUploadStatus() {
  els.uploadStatus.textContent = '';
  els.uploadStatus.className = 'upload-status';
}

async function handleUpload() {
  if (!state.selectedFile || state.isUploading) return;

  state.isUploading = true;
  els.uploadBtn.disabled = true;
  els.uploadBtn.querySelector('.btn-upload-text').hidden = true;
  els.uploadBtn.querySelector('.btn-upload-loading').hidden = false;
  showUploadStatus('Extracting text and generating embeddings…', 'info');

  const form = new FormData();
  form.append('file', state.selectedFile);

  try {
    const res = await fetch(ENDPOINTS.upload, { method: 'POST', body: form });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.detail || data.message || 'Upload failed');
    }

    // Update state
    state.activeDocId = data.doc_id;

    // Update doc card
    els.docName.textContent = data.filename;
    els.docChunks.textContent = `${data.chunks} chunks`;
    els.docId.textContent = `ID: ${data.doc_id}`;
    els.docCard.hidden = false;

    // Update chat subtitle
    els.chatSubtitle.textContent = `Active: ${data.filename}`;

    showUploadStatus(`✓ Indexed ${data.chunks} chunks — ready to chat!`, 'success');
    showEmptyState(false);

  } catch (err) {
    showUploadStatus(`✗ ${err.message}`, 'error');
  } finally {
    state.isUploading = false;
    els.uploadBtn.disabled = false;
    els.uploadBtn.querySelector('.btn-upload-text').hidden = false;
    els.uploadBtn.querySelector('.btn-upload-loading').hidden = true;
  }
}

// ─── Chat Logic ───────────────────────────────────────────────────────────────

function showEmptyState(show) {
  els.emptyState.hidden = !show;
  els.emptyState.setAttribute('aria-hidden', !show);
}

function scrollToBottom() {
  els.messagesContainer.scrollTo({
    top: els.messagesContainer.scrollHeight,
    behavior: 'smooth',
  });
}

function appendMessage({ role, content, sources = [], id = null }) {
  showEmptyState(false);

  const isUser = role === 'user';
  const msgId = id || `msg_${Date.now()}`;

  const avatar = isUser
    ? '<span>U</span>'
    : `<svg width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="5" r="3" stroke="currentColor" stroke-width="1.5"/><path d="M2 14c0-3.3 2.7-6 6-6s6 2.7 6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`;

  const sourcesHtml = (!isUser && sources.length > 0) ? `
    <div class="message-sources">
      <button class="sources-toggle" onclick="toggleSources('${msgId}')" aria-expanded="false" aria-controls="sources_${msgId}">
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M2 3h8M2 6h8M2 9h5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
        ${sources.length} source${sources.length > 1 ? 's' : ''} retrieved
      </button>
      <div class="sources-list" id="sources_${msgId}" hidden>
        ${sources.map(s => `<div class="source-chip">${escapeHtml(s)}</div>`).join('')}
      </div>
    </div>` : '';

  const html = `
    <div class="message ${role}" id="${msgId}" role="listitem">
      <div class="message-avatar" aria-hidden="true">${avatar}</div>
      <div class="message-body">
        <div class="message-bubble">${isUser ? escapeHtml(content) : renderMarkdown(content)}</div>
        <time class="message-time" datetime="${new Date().toISOString()}">${formatTime()}</time>
        ${sourcesHtml}
      </div>
    </div>`;

  els.messagesList.insertAdjacentHTML('beforeend', html);
  scrollToBottom();
  return msgId;
}

function appendTypingIndicator() {
  const id = 'typing_indicator';
  const html = `
    <div class="message assistant typing-indicator" id="${id}" aria-label="Assistant is thinking" role="status">
      <div class="message-avatar" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="5" r="3" stroke="currentColor" stroke-width="1.5"/><path d="M2 14c0-3.3 2.7-6 6-6s6 2.7 6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
      </div>
      <div class="message-body">
        <div class="message-bubble">
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
        </div>
      </div>
    </div>`;
  els.messagesList.insertAdjacentHTML('beforeend', html);
  scrollToBottom();
}

function removeTypingIndicator() {
  const el = document.getElementById('typing_indicator');
  if (el) el.remove();
}

function renderMarkdown(text) {
  // Basic markdown: bold, inline code, newlines
  return escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code style="background:rgba(99,102,241,0.15);padding:1px 5px;border-radius:4px;font-size:0.85em">$1</code>')
    .replace(/\n/g, '<br>');
}

window.toggleSources = function(msgId) {
  const list = document.getElementById(`sources_${msgId}`);
  const btn = list?.previousElementSibling;
  if (!list || !btn) return;
  const expanded = btn.getAttribute('aria-expanded') === 'true';
  btn.setAttribute('aria-expanded', !expanded);
  list.hidden = expanded;
};

async function sendMessage() {
  const query = els.queryInput.value.trim();
  if (!query || state.isQuerying) return;

  if (!state.activeDocId) {
    showUploadStatus('Please upload a PDF first.', 'error');
    return;
  }

  // Clear input
  els.queryInput.value = '';
  updateCharCount();
  adjustTextareaHeight();

  // Render user message
  appendMessage({ role: 'user', content: query });

  // Show typing
  state.isQuerying = true;
  els.sendBtn.disabled = true;
  appendTypingIndicator();

  try {
    const res = await fetch(ENDPOINTS.chat, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        session_id: state.sessionId,
        top_k: 5,
      }),
    });

    const data = await res.json();
    removeTypingIndicator();

    if (!res.ok || !data.success) {
      throw new Error(data.detail || data.message || 'Chat request failed');
    }

    appendMessage({
      role: 'assistant',
      content: data.answer,
      sources: data.sources || [],
    });

  } catch (err) {
    removeTypingIndicator();
    appendMessage({ role: 'assistant', content: `⚠ Error: ${err.message}` });
  } finally {
    state.isQuerying = false;
    els.sendBtn.disabled = false;
    els.queryInput.focus();
  }
}

function clearConversation() {
  els.messagesList.innerHTML = '';
  state.sessionId = `session_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  showEmptyState(true);
}

// ─── Input Auto-Resize ────────────────────────────────────────────────────────

function adjustTextareaHeight() {
  const ta = els.queryInput;
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight, 160) + 'px';
}

function updateCharCount() {
  const len = els.queryInput.value.length;
  const max = 2000;
  els.charCount.textContent = `${len} / ${max}`;
  els.charCount.className = 'char-count' + (len > 1800 ? ' near-limit' : '') + (len >= max ? ' at-limit' : '');
  els.sendBtn.disabled = len === 0 || state.isQuerying;
}

// ─── Health Check ─────────────────────────────────────────────────────────────

async function checkHealth() {
  try {
    const res = await fetch(ENDPOINTS.health);
    const data = await res.json();
    const healthy = data.status === 'healthy';

    els.statusDot.className = `status-dot ${healthy ? 'healthy' : 'degraded'}`;
    els.statusLabel.textContent = healthy ? 'All systems operational' : 'Some services degraded';

    const svc = data.services || {};

    setServiceStatus(els.statusMilvus, svc.milvus?.status === 'connected', svc.milvus?.entities ?? '—');
    setServiceStatus(els.statusOllama, svc.ollama?.status === 'reachable', svc.ollama?.model_available ? 'Model ready' : 'Model missing');
    setServiceStatus(els.statusEmbedding, svc.embedding_model?.status === 'loaded', svc.embedding_model?.dimension ? `dim ${svc.embedding_model.dimension}` : '—');

  } catch {
    els.statusDot.className = 'status-dot error';
    els.statusLabel.textContent = 'Backend unreachable';
  }
}

function setServiceStatus(el, ok, valueText) {
  const dot = el.querySelector('.status-item-dot');
  const val = el.querySelector('.status-item-value');
  dot.className = `status-item-dot ${ok ? 'ok' : 'err'}`;
  val.textContent = valueText;
}

// ─── Event Listeners ──────────────────────────────────────────────────────────

// Sidebar toggle
els.sidebarToggle.addEventListener('click', () => {
  const collapsed = els.sidebar.classList.toggle('collapsed');
  els.sidebarToggle.setAttribute('aria-expanded', !collapsed);
});

// Drag and drop
els.dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropZone.classList.add('drag-over');
});
els.dropZone.addEventListener('dragleave', () => els.dropZone.classList.remove('drag-over'));
els.dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropZone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});
els.dropZone.addEventListener('click', () => els.fileInput.click());
els.dropZone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') els.fileInput.click(); });

// File input
els.fileInput.addEventListener('change', () => {
  if (els.fileInput.files?.[0]) setSelectedFile(els.fileInput.files[0]);
});

// File remove
els.fileRemove.addEventListener('click', (e) => { e.stopPropagation(); clearSelectedFile(); });

// Upload button
els.uploadBtn.addEventListener('click', handleUpload);

// Send button
els.sendBtn.addEventListener('click', sendMessage);

// Textarea
els.queryInput.addEventListener('input', () => { updateCharCount(); adjustTextareaHeight(); });
els.queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});

// Clear button
els.clearBtn.addEventListener('click', clearConversation);

// Suggestion chips
document.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    if (!state.activeDocId) {
      showUploadStatus('Upload a PDF first to use suggestions.', 'error');
      return;
    }
    els.queryInput.value = chip.dataset.query;
    updateCharCount();
    adjustTextareaHeight();
    els.queryInput.focus();
  });
});

// Status toggle
els.statusToggle.addEventListener('click', () => {
  const expanded = els.statusToggle.getAttribute('aria-expanded') === 'true';
  els.statusToggle.setAttribute('aria-expanded', !expanded);
  els.statusDetails.hidden = expanded;
});

// ─── Init ─────────────────────────────────────────────────────────────────────

(function init() {
  showEmptyState(true);
  checkHealth();
  // Poll health every 30 seconds
  setInterval(checkHealth, 30_000);
})();
