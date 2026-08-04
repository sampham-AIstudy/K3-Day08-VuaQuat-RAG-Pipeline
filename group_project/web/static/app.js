"use strict";

const elements = {
  form: document.querySelector("#chatForm"),
  input: document.querySelector("#messageInput"),
  send: document.querySelector("#sendButton"),
  messages: document.querySelector("#messages"),
  empty: document.querySelector("#emptyState"),
  topK: document.querySelector("#topK"),
  newChat: document.querySelector("#newChatButton"),
  conversationList: document.querySelector("#conversationList"),
  statusDot: document.querySelector("#statusDot"),
  statusText: document.querySelector("#statusText"),
  systemDetail: document.querySelector("#systemDetail"),
  sidebar: document.querySelector("#sidebar"),
  menu: document.querySelector("#menuButton"),
  backdrop: document.querySelector("#backdrop"),
};

const sessionKey = "vinuni-rag-session";
let sessionId = localStorage.getItem(sessionKey) || crypto.randomUUID().replaceAll("-", "");
localStorage.setItem(sessionKey, sessionId);
let isSending = false;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatAnswer(text) {
  const escaped = escapeHtml(text);
  const withCitations = escaped.replace(/\[Nguồn:\s*([^\]]+)\]/gi, '<span class="citation">[Nguồn: $1]</span>');
  const lines = withCitations.split(/\r?\n/);
  let html = "";
  let inList = false;
  for (const line of lines) {
    if (line.trim().startsWith("- ")) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${line.trim().slice(2)}</li>`;
      continue;
    }
    if (inList) { html += "</ul>"; inList = false; }
    if (line.trim()) html += `<p>${line}</p>`;
  }
  if (inList) html += "</ul>";
  return html || "<p>Không có nội dung.</p>";
}

function sourceMarkup(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return "";
  const items = sources.map((source) => {
    const title = escapeHtml(source.title || `Tài liệu ${source.rank}`);
    const heading = source.url
      ? `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${title}</a>`
      : title;
    return `
      <article class="source-item">
        <div class="source-heading">
          <span class="source-rank">${source.rank}</span>
          <span class="source-title">${heading}</span>
          <span class="source-score">${Number(source.score || 0).toFixed(4)}</span>
        </div>
        <p>${escapeHtml(source.excerpt || "")}</p>
      </article>`;
  }).join("");
  return `<details class="source-list"><summary>${sources.length} nguồn đã sử dụng</summary>${items}</details>`;
}

function confidenceMarkup(confidence) {
  if (!confidence || !confidence.label) return "";
  const labels = { high: "Tin cậy cao", medium: "Cần kiểm tra", low: "Chưa đủ bằng chứng", general: "Kiến thức chung" };
  const label = labels[confidence.label] || confidence.label;
  const score = Number(confidence.score || 0);
  return `<span class="confidence ${escapeHtml(confidence.label)}" title="Điểm cosine dùng để hiệu chỉnh độ tin cậy">${escapeHtml(label)} · ${score.toFixed(2)}</span>`;
}

function generationNoticeMarkup(notice) {
  if (!notice) return "";
  return `<span class="generation-notice">${escapeHtml(notice)}</span>`;
}

function addMessage(role, content, sources = [], pending = false, metadata = {}) {
  elements.empty.hidden = true;
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const who = role === "user" ? "Bạn" : "Trợ lý";
  const avatar = role === "user" ? "B" : "VU";
  article.innerHTML = `
    <div class="avatar" aria-hidden="true">${avatar}</div>
    <div class="message-body">
      <div class="message-label">${who}</div>
      <div class="message-content">${pending
        ? '<span class="typing" aria-label="Đang xử lý"><span></span><span></span><span></span></span><span class="working-text">Đang xử lý...</span>'
        : formatAnswer(content)}</div>
      <div class="message-meta">${pending ? "" : confidenceMarkup(metadata.confidence) + generationNoticeMarkup(metadata.generation_notice)}</div>
      <div class="message-sources">${pending ? "" : sourceMarkup(sources)}</div>
    </div>`;
  elements.messages.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "end" });
  return article;
}

function clearMessages() {
  elements.messages.querySelectorAll(".message").forEach((item) => item.remove());
  elements.empty.hidden = false;
}

function formatSessionDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit" });
}

function renderConversationList(sessions) {
  if (!Array.isArray(sessions) || sessions.length === 0) {
    elements.conversationList.innerHTML = '<p class="history-empty">Chưa có cuộc trò chuyện nào.</p>';
    return;
  }
  elements.conversationList.innerHTML = sessions.map((session) => {
    const id = escapeHtml(session.session_id);
    const active = session.session_id === sessionId ? " active" : "";
    return `
      <div class="conversation-item${active}" data-session-id="${id}">
        <button class="conversation-open" type="button" title="${escapeHtml(session.title)}">
          <span>${escapeHtml(session.title || "Cuộc trò chuyện")}</span>
          <time>${formatSessionDate(session.updated_at)}</time>
        </button>
        <button class="conversation-delete" type="button" data-delete-session="${id}" aria-label="Xóa cuộc trò chuyện">×</button>
      </div>`;
  }).join("");
}

async function loadConversationList() {
  try {
    const response = await fetch("/api/sessions");
    if (!response.ok) throw new Error("Không tải được lịch sử");
    const data = await response.json();
    renderConversationList(data.sessions || []);
  } catch (_) {
    elements.conversationList.innerHTML = '<p class="history-empty">Không tải được lịch sử.</p>';
  }
}

function resizeInput() {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 150)}px`;
}

async function sendMessage(message) {
  if (isSending) return;
  isSending = true;
  elements.send.disabled = true;
  addMessage("user", message);
  const pending = addMessage("assistant", "", [], true);
  elements.input.value = "";
  resizeInput();

  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        top_k: Number(elements.topK.value),
      }),
    });
    if (!response.ok || !response.body) throw new Error("Không thể xử lý câu hỏi");
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let answer = "";
    let completed = false;
    let refreshSessions = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "status") {
          pending.querySelector(".working-text").textContent = event.message;
        } else if (event.type === "answer_delta") {
          answer += event.text || "";
          pending.querySelector(".message-content").innerHTML = formatAnswer(answer);
        } else if (event.type === "error") {
          throw new Error(event.error || "Không thể xử lý câu hỏi");
        } else if (event.type === "done") {
          completed = true;
          sessionId = event.session_id;
          localStorage.setItem(sessionKey, sessionId);
          pending.querySelector(".message-meta").innerHTML = confidenceMarkup(event.confidence) + generationNoticeMarkup(event.generation_notice);
          pending.querySelector(".message-sources").innerHTML = sourceMarkup(event.sources || []);
          refreshSessions = true;
        }
      }
      if (done) break;
    }
    if (!completed) throw new Error("Kết nối kết thúc trước khi nhận đủ câu trả lời");
    if (refreshSessions) await loadConversationList();
  } catch (error) {
    pending.querySelector(".message-content").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
  } finally {
    isSending = false;
    elements.send.disabled = false;
    elements.input.focus();
  }
}

async function loadHistory(targetSessionId = sessionId) {
  clearMessages();
  try {
    const response = await fetch("/api/history", { headers: { "X-Session-ID": targetSessionId } });
    if (!response.ok) throw new Error("Không tải được hội thoại");
    const data = await response.json();
    sessionId = data.session_id;
    localStorage.setItem(sessionKey, sessionId);
    for (const message of data.messages || []) {
      addMessage(message.role, message.content, message.sources || [], false, message);
    }
  } catch (_) {
    // A fresh chat remains usable when history loading fails.
  }
}

async function startNewChat() {
  sessionId = crypto.randomUUID().replaceAll("-", "");
  localStorage.setItem(sessionKey, sessionId);
  clearMessages();
  await loadConversationList();
  elements.input.focus();
  closeSidebar();
}

async function switchConversation(targetSessionId) {
  if (isSending || !targetSessionId || targetSessionId === sessionId) return;
  sessionId = targetSessionId;
  localStorage.setItem(sessionKey, sessionId);
  await loadHistory(sessionId);
  await loadConversationList();
  closeSidebar();
  elements.input.focus();
}

async function deleteConversation(targetSessionId) {
  if (isSending || !targetSessionId) return;
  try {
    const response = await fetch(`/api/session/${encodeURIComponent(targetSessionId)}`, { method: "DELETE" });
    if (!response.ok) throw new Error("Không thể xóa cuộc trò chuyện");
    if (targetSessionId === sessionId) {
      sessionId = crypto.randomUUID().replaceAll("-", "");
      localStorage.setItem(sessionKey, sessionId);
      clearMessages();
    }
    await loadConversationList();
  } catch (error) {
    window.alert(error.message);
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const ready = data.index_ready && data.storage_ready;
    elements.statusDot.classList.add(ready ? "ready" : "error");
    const storageLabel = data.storage_backend === "sqlite" ? "SQLite cục bộ" : data.storage_backend;
    elements.statusText.textContent = ready ? "Hệ thống sẵn sàng" : "Hệ thống đang degraded";
    elements.systemDetail.textContent = `RAG local · Lịch sử: ${storageLabel}`;
  } catch (_) {
    elements.statusDot.classList.add("error");
    elements.statusText.textContent = "Không kết nối được backend";
    elements.systemDetail.textContent = "Kiểm tra tiến trình Flask local.";
  }
}

function openSidebar() {
  elements.sidebar.classList.add("open");
  elements.backdrop.hidden = false;
  elements.menu.setAttribute("aria-expanded", "true");
}

function closeSidebar() {
  elements.sidebar.classList.remove("open");
  elements.backdrop.hidden = true;
  elements.menu.setAttribute("aria-expanded", "false");
}

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = elements.input.value.trim();
  if (message) sendMessage(message);
});
elements.input.addEventListener("input", resizeInput);
elements.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});
elements.newChat.addEventListener("click", startNewChat);
elements.conversationList.addEventListener("click", (event) => {
  const deleteButton = event.target.closest("[data-delete-session]");
  if (deleteButton) {
    deleteConversation(deleteButton.dataset.deleteSession);
    return;
  }
  const item = event.target.closest("[data-session-id]");
  if (item) switchConversation(item.dataset.sessionId);
});
elements.menu.addEventListener("click", () => elements.sidebar.classList.contains("open") ? closeSidebar() : openSidebar());
elements.backdrop.addEventListener("click", closeSidebar);
document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.input.value = button.dataset.question;
    resizeInput();
    closeSidebar();
    elements.input.focus();
  });
});

loadHistory().then(loadConversationList);
checkHealth();
elements.input.focus();
