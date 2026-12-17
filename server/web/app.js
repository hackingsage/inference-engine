// The chat UI: plain JavaScript, no framework, no build step.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { convId: null, busy: false, abort: null };
const settings = JSON.parse(localStorage.getItem("chat-settings") || "{}");
const opt = (k, d) => (settings[k] === undefined ? d : settings[k]);

// ---------------------------------------------------------------- markdown
// Model output is untrusted: escape EVERYTHING first, then turn a small Markdown subset into
// HTML. Nothing the model writes can become a <script> or an attribute.
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}

function markdown(src) {
  const out = [];
  const lines = esc(src).split("\n");
  let list = null; // "ul" | "ol"
  let para = [];
  const flushPara = () => { if (para.length) { out.push("<p>" + inline(para.join("<br>")) + "</p>"); para = []; } };
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^```\s*([\w+-]*)/);
    if (fence) {
      flushPara(); closeList();
      const code = [];
      while (++i < lines.length && !lines[i].startsWith("```")) code.push(lines[i]);
      out.push(`<pre><code>${code.join("\n")}</code></pre>`); // unclosed fence while streaming: show what we have
      continue;
    }
    const h = line.match(/^#{1,6}\s+(.*)/);
    const ul = line.match(/^\s*[-*]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (h) { flushPara(); closeList(); out.push(`<h3>${inline(h[1])}</h3>`); }
    else if (ul || ol) {
      flushPara();
      const kind = ul ? "ul" : "ol";
      if (list !== kind) { closeList(); out.push(`<${kind}>`); list = kind; }
      out.push(`<li>${inline((ul || ol)[1])}</li>`);
    } else if (line.trim() === "") { flushPara(); closeList(); }
    else { closeList(); para.push(line); }
  }
  flushPara(); closeList();
  return out.join("");
}

function addCopyButtons(el) {
  el.querySelectorAll("pre").forEach((pre) => {
    const b = document.createElement("button");
    b.className = "copy"; b.type = "button"; b.textContent = "Copy";
    b.onclick = () => navigator.clipboard.writeText(pre.innerText.replace(/Copy(ied)?$/, "")).then(() => (b.textContent = "Copied"));
    pre.appendChild(b);
  });
}

// ---------------------------------------------------------------- API
// Only needed when the gateway runs with -api-keys.
const authHeaders = () => (opt("apiKey", "") ? { Authorization: `Bearer ${opt("apiKey", "")}` } : {});

async function api(path, options = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json", ...authHeaders() }, ...options });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
  return r.status === 204 ? null : r.json();
}

// ---------------------------------------------------------------- rendering
const thread = $("thread");

function messageEl(role) {
  $("empty").hidden = true;
  const el = document.createElement("article");
  el.className = `msg ${role}`;
  el.innerHTML = '<div class="body"></div>';
  thread.appendChild(el);
  return el;
}

function toolHTML(t) {
  const label = t.name === "calculator" ? "Calculator" : "Clock";
  const input = t.input ? `<code>${esc(t.input)}</code> = ` : "";
  return `<div class="tool">${label}: ${input}<code>${esc(t.result)}</code></div>`;
}

function renderMessage(m, isLast) {
  const el = messageEl(m.role);
  const body = el.querySelector(".body");
  if (m.role === "user") { body.textContent = m.content; return; }
  body.innerHTML = (m.tool ? toolHTML(m.tool) : "") + markdown(m.content) + (m.stopped ? '<p class="status">Stopped.</p>' : "");
  addCopyButtons(body);
  if (isLast) addMeta(el, null);
}

function addMeta(el, speed) {
  const meta = document.createElement("div");
  meta.className = "meta";
  if (speed) meta.innerHTML = `<span class="speed"><strong>${speed.rate.toFixed(1)}</strong> tokens/s, ${speed.tokens} tokens</span>`;
  const regen = document.createElement("button");
  regen.type = "button"; regen.textContent = "Regenerate";
  regen.onclick = () => send({ regenerate: true });
  meta.appendChild(regen);
  el.appendChild(meta);
}

const scrollDown = () => (thread.scrollTop = thread.scrollHeight);

// ---------------------------------------------------------------- conversations
async function loadList() {
  const list = await api("/api/conversations");
  const current = list.find((c) => c.id === state.convId);
  if (current) $("convTitle").textContent = current.title;
  const ul = $("convList");
  ul.innerHTML = "";
  for (const c of list) {
    const li = document.createElement("li");
    if (c.id === state.convId) li.setAttribute("aria-current", "true");
    const a = document.createElement("a");
    a.href = `#${c.id}`; a.textContent = c.title;
    const del = document.createElement("button");
    del.className = "icon-btn del"; del.type = "button"; del.textContent = "✕";
    del.setAttribute("aria-label", `Delete "${c.title}"`);
    del.onclick = async () => {
      if (!confirm(`Delete "${c.title}"? This can't be undone.`)) return;
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (c.id === state.convId) location.hash = "";
      loadList();
    };
    li.append(a, del);
    ul.appendChild(li);
  }
}

async function openConversation(id) {
  state.convId = id || null;
  thread.querySelectorAll(".msg").forEach((m) => m.remove());
  $("empty").hidden = !!id;
  $("convTitle").textContent = "New chat";
  $("sidebar").classList.remove("open");
  if (id) {
    try {
      const c = await api(`/api/conversations/${id}`);
      $("convTitle").textContent = c.title;
      c.messages.forEach((m, i) => renderMessage(m, i === c.messages.length - 1));
      scrollDown();
    } catch {
      location.hash = "";
    }
  }
  loadList();
}

// ---------------------------------------------------------------- sending + streaming
async function send({ regenerate = false } = {}) {
  if (state.busy) return;
  const input = $("input");
  const content = input.value.trim();
  if (!regenerate && !content) return;

  if (!state.convId) {
    const c = await api("/api/conversations", { method: "POST", body: JSON.stringify({ system: opt("system", "") }) });
    state.convId = c.id;
    history.replaceState(null, "", `#${c.id}`);
  }
  if (regenerate) {
    const last = thread.querySelector(".msg.assistant:last-of-type");
    if (last && last === thread.lastElementChild) last.remove();
  } else {
    renderMessage({ role: "user", content }, false);
    input.value = ""; autosize();
  }
  thread.querySelectorAll(".meta").forEach((m) => m.remove());

  const el = messageEl("assistant");
  const body = el.querySelector(".body");
  body.innerHTML = '<p class="status">Thinking…</p>';
  scrollDown();
  setBusy(true);

  let toolBlock = "", text = "", tokens = 0, firstAt = 0;
  const paint = () => {
    body.innerHTML = toolBlock + markdown(text);
    scrollDown();
  };
  state.abort = new AbortController();
  try {
    const r = await fetch(`/api/conversations/${state.convId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ content, regenerate, tools: opt("tools", true), memory: opt("memory", true), temperature: opt("temp", 0.7) }),
      signal: state.abort.signal,
    });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) { // one Server-Sent Event per blank-line-terminated block
        const line = buf.slice(0, cut).replace(/^data: /, "");
        buf = buf.slice(cut + 2);
        const ev = JSON.parse(line);
        if (ev.type === "status") body.innerHTML = toolBlock + `<p class="status">${esc(ev.text)}</p>`;
        else if (ev.type === "tool") { toolBlock = toolHTML(ev); paint(); }
        else if (ev.type === "token") {
          if (!firstAt) firstAt = performance.now();
          tokens++; text += ev.text; paint();
        } else if (ev.type === "error") throw new Error(ev.message);
        else if (ev.type === "done" && ev.usage?.completion_tokens) tokens = ev.usage.completion_tokens;
      }
    }
    addCopyButtons(body);
    const secs = firstAt ? (performance.now() - firstAt) / 1000 : 0;
    addMeta(el, secs > 0 ? { rate: tokens / secs, tokens } : null);
  } catch (e) {
    if (e.name === "AbortError") {
      body.innerHTML = toolBlock + markdown(text) + '<p class="status">Stopped.</p>';
      addMeta(el, null);
    } else {
      body.innerHTML = toolBlock + markdown(text) + `<p class="status error">Couldn't get an answer: ${esc(e.message)}. Is the engine running?</p>`;
    }
  } finally {
    setBusy(false);
    loadList();
  }
}

function setBusy(b) {
  state.busy = b;
  thread.setAttribute("aria-busy", String(b));
  $("send").hidden = b;
  $("stop").hidden = !b;
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = t.scrollHeight + "px";
}

// ---------------------------------------------------------------- memory + settings
async function openMemory() {
  const facts = await api("/api/memory");
  const ul = $("memoryList");
  ul.innerHTML = facts.length ? "" : '<li class="muted">Nothing yet. Tell the assistant about yourself and it will remember.</li>';
  for (const f of facts) {
    const li = document.createElement("li");
    const span = document.createElement("span");
    span.textContent = f.text;
    const b = document.createElement("button");
    b.type = "button"; b.textContent = "Forget";
    b.onclick = async () => { await api(`/api/memory/${f.id}`, { method: "DELETE" }); li.remove(); };
    li.append(span, b);
    ul.appendChild(li);
  }
  $("memoryDialog").showModal();
}

function openSettings() {
  $("setTools").checked = opt("tools", true);
  $("setMemory").checked = opt("memory", true);
  $("setTemp").value = opt("temp", 0.7);
  $("tempValue").textContent = opt("temp", 0.7);
  $("setSystem").value = opt("system", "");
  $("setKey").value = opt("apiKey", "");
  $("settingsDialog").showModal();
}

$("settingsDialog").addEventListener("close", () => {
  Object.assign(settings, {
    tools: $("setTools").checked, memory: $("setMemory").checked,
    temp: parseFloat($("setTemp").value), system: $("setSystem").value, apiKey: $("setKey").value.trim(),
  });
  localStorage.setItem("chat-settings", JSON.stringify(settings));
});
$("setTemp").oninput = (e) => ($("tempValue").textContent = e.target.value);

// ---------------------------------------------------------------- wiring
$("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$("input").addEventListener("input", autosize);
$("stop").onclick = () => state.abort?.abort();
$("newChat").onclick = () => { location.hash = ""; openConversation(null); $("input").focus(); };
$("openMemory").onclick = openMemory;
$("openSettings").onclick = openSettings;
$("toggleSidebar").onclick = () => $("sidebar").classList.toggle("open");
window.addEventListener("hashchange", () => { if (!state.busy) openConversation(location.hash.slice(1)); });

openConversation(location.hash.slice(1));
