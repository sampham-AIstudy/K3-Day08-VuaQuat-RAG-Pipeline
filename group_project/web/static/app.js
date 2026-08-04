"use strict";

const elements = {
  form: document.querySelector("#chatForm"),
  input: document.querySelector("#messageInput"),
  send: document.querySelector("#sendButton"),
  messages: document.querySelector("#messages"),
  empty: document.querySelector("#emptyState"),
  topK: document.querySelector("#topK"),
  newChat: document.querySelector("#newChatButton"),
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

function addMessage(role, content, sources = [], pending = false) {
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
        ? '<span class="typing" aria-label="Đang xử lý"><span></span><span></span><span></span></span>'
        : formatAnswer(content)}</div>
      ${pending ? "" : sourceMarkup(sources)}
    </div>`;
  elements.messages.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "end" });
  return article;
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
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        top_k: Number(elements.topK.value),
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Không thể xử lý câu hỏi");
    sessionId = data.session_id;
    localStorage.setItem(sessionKey, sessionId);
    pending.remove();
    addMessage("assistant", data.answer, data.sources || []);
  } catch (error) {
    pending.querySelector(".message-content").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
  } finally {
    isSending = false;
    elements.send.disabled = false;
    elements.input.focus();
  }
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history", { headers: { "X-Session-ID": sessionId } });
    const data = await response.json();
    sessionId = data.session_id;
    localStorage.setItem(sessionKey, sessionId);
    for (const message of data.messages || []) {
      addMessage(message.role, message.content, message.sources || []);
    }
  } catch (_) {
    // A fresh chat remains usable when history loading fails.
  }
}

async function clearChat() {
  try { await fetch(`/api/session/${encodeURIComponent(sessionId)}`, { method: "DELETE" }); } catch (_) {}
  sessionId = crypto.randomUUID().replaceAll("-", "");
  localStorage.setItem(sessionKey, sessionId);
  elements.messages.querySelectorAll(".message").forEach((item) => item.remove());
  elements.empty.hidden = false;
  elements.input.focus();
  closeSidebar();
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const ready = data.index_ready && data.storage_ready;
    elements.statusDot.classList.add(ready ? "ready" : "error");
    const storageLabel = data.storage_backend === "mongodb_atlas" ? "MongoDB Atlas" : "RAM tạm thời";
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
elements.newChat.addEventListener("click", clearChat);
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

loadHistory();
checkHealth();
elements.input.focus();
