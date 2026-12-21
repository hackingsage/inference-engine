// The chat UI: plain JavaScript, no framework, no build step. Markdown lives in markdown.js.
"use strict";

const $ = (id) => document.getElementById(id);
// abort: the running answer's AbortController, or null. image: the attached picture, as a data: URL.
const state = { convId: null, abort: null, image: "" };
const settings = JSON.parse(localStorage.getItem("chat-settings") || "{}");
const opt = (k, d) => (settings[k] === undefined ? d : settings[k]);

function button(text, onclick) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = text; b.onclick = onclick;
  return b;
}

// ---------------------------------------------------------------- API
// Only needed when the gateway runs with -api-keys.
const authHeaders = () => (opt("apiKey", "") ? { Authorization: `Bearer ${opt("apiKey", "")}` } : {});

async function request(path, options = {}) {
  let r;
  try {
    r = await fetch(path, { headers: { "Content-Type": "application/json", ...authHeaders() }, ...options });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("The server isn't answering. Start it, then try again.");
  }
  if (r.status === 401) throw new Error("This server needs an API key. Add it in Settings.");
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
  return r;
}
const api = async (path, options) => {
  const r = await request(path, options);
  return r.status === 204 ? null : r.json();
};

// ---------------------------------------------------------------- engine status
let modelName = "Engine", retry = 0;

async function checkEngine() {
  clearTimeout(retry);
  const up = await fetch("/healthz").then((r) => r.ok, () => false);
  $("engine").dataset.state = up ? "ready" : "down";
  $("engineText").textContent = up ? `${modelName} ready` : "Engine not running";
  if (!up) retry = setTimeout(checkEngine, 3000);
}

// ---------------------------------------------------------------- scrolling
const thread = $("thread");
let follow = true; // keep the newest text in view, until the reader scrolls away from it

thread.addEventListener("scroll", () => {
  follow = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60;
  $("jump").hidden = follow;
});
function scrollDown(force) {
  if (force) follow = true;
  if (follow) thread.scrollTop = thread.scrollHeight;
  $("jump").hidden = follow;
}

// ---------------------------------------------------------------- rendering
function messageEl(role) {
  $("empty").hidden = true;
  const el = document.createElement("article");
  el.className = `msg ${role}`;
  el.innerHTML = `<h3 class="visually-hidden">${role === "user" ? "You" : "Assistant"}</h3><div class="body"></div>`;
  thread.appendChild(el);
  return el;
}

function toolHTML(t) {
  const label = t.name === "calculator" ? "Calculator" : "Clock";
  const input = t.input ? `<code>${esc(t.input)}</code> = ` : "";
  return `<p class="tool"><span>${label}</span> ${input}<code>${esc(t.result)}</code></p>`;
}

function userBody(body, text, image) {
  body.textContent = text;
  if (!image) return;
  const img = document.createElement("img");
  img.src = image; img.alt = "Attached picture";
  body.prepend(img);
}

function renderMessage(m, isLast) {
  const el = messageEl(m.role);
  const body = el.querySelector(".body");
  if (m.role === "user") {
    userBody(body, m.content, m.image);
    // Saved without an answer: the engine failed, or the page was closed too early.
    if (isLast) addActions(messageEl("assistant"), { note: "This message has no answer yet." });
    return el;
  }
  body.innerHTML = (m.tool ? toolHTML(m.tool) : "") + markdown(m.content);
  addActions(el, { text: m.content, regenerate: isLast, note: m.stopped ? "You stopped this answer." : "" });
  return el;
}

// What goes under an answer: a note or error, how the time was spent, and the buttons.
function addActions(el, { text = "", regenerate = true, note = "", error = "", time = null }) {
  if (note || error) {
    const p = document.createElement("p");
    p.className = error ? "note error" : "note";
    p.textContent = error || note;
    el.appendChild(p);
  }
  const row = document.createElement("div");
  row.className = "actions";
  if (text) row.appendChild(button("Copy", (e) => copy(text, e.target)));
  if (regenerate) {
    const b = button("Try again", () => send({ regenerate: true }));
    b.className = "again";
    row.appendChild(b);
  }
  if (time) {
    // The strip: how long until the first word (reading, choosing a tool), and how long the rest took.
    const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;
    const t = document.createElement("div");
    t.className = "timing";
    t.innerHTML = `<span class="strip" aria-hidden="true"><i style="flex-grow:${time.wait}"></i><i style="flex-grow:${time.write}"></i></span>
      <span>First word after <b>${secs(time.wait)}</b>${time.rate ? `, then <b>${time.rate.toFixed(0)}</b> tokens per second` : ""}</span>`;
    row.appendChild(t);
  }
  el.appendChild(row);
}

async function copy(text, b) {
  const label = b.textContent;
  try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; }
  catch { b.textContent = "Couldn't copy"; } // browsers allow it only on localhost and https
  setTimeout(() => (b.textContent = label), 1500);
}
thread.addEventListener("click", (e) => {
  if (e.target.matches("[data-copy]")) copy(e.target.closest(".code").querySelector("code").textContent, e.target);
});

// ---------------------------------------------------------------- conversations
function dayGroup(iso) {
  const midnight = new Date().setHours(0, 0, 0, 0);
  const days = Math.ceil((midnight - new Date(iso)) / 86400000);
  return days <= 0 ? "Today" : days === 1 ? "Yesterday" : days <= 7 ? "Last 7 days" : "Older";
}

async function loadList() {
  const nav = $("convList");
  let list;
  try { list = await api("/api/conversations"); }
  catch (e) {
    nav.innerHTML = `<p class="nav-note">${esc(e.message)}</p>`;
    return;
  }
  const current = list.find((c) => c.id === state.convId);
  if (current) setTitle(current.title);
  nav.innerHTML = list.length ? "" : '<p class="nav-note">Your conversations will be listed here.</p>';
  let group = "", ul;
  for (const c of list) { // newest first
    if (dayGroup(c.updated) !== group) {
      group = dayGroup(c.updated);
      const h = document.createElement("h2");
      h.textContent = group;
      ul = document.createElement("ul");
      nav.append(h, ul);
    }
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = `#${c.id}`; a.textContent = c.title; a.title = c.title;
    if (c.id === state.convId) a.setAttribute("aria-current", "page");
    const del = button("", async () => {
      if (!confirm(`Delete "${c.title}"? This can't be undone.`)) return;
      try { await api(`/api/conversations/${c.id}`, { method: "DELETE" }); }
      catch (e) { return alert(`Couldn't delete it. ${e.message}`); }
      if (c.id === state.convId) go("");
      else loadList();
    });
    del.className = "del";
    del.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15"/></svg>';
    del.setAttribute("aria-label", `Delete "${c.title}"`);
    li.append(a, del);
    ul.appendChild(li);
  }
}

function setTitle(title) {
  $("convTitle").textContent = title;
  document.title = title === "New chat" ? "Local Chat" : `${title} - Local Chat`;
}

// Show a conversation ("" = a new one) by changing the address, so Back works.
function go(id) {
  if (location.hash.slice(1) !== id) location.hash = id; // "hashchange" opens it
  else openConversation(id);
}

async function openConversation(id) {
  state.abort?.abort(); // leaving stops the answer; the server keeps what was written so far
  state.convId = id || null;
  thread.querySelectorAll(".msg").forEach((m) => m.remove());
  $("empty").hidden = !!id;
  setTitle("New chat");
  showSidebar(false);
  scrollDown(true);
  if (matchMedia("(hover: hover)").matches) $("input").focus(); // on a phone this would open the keyboard
  if (id) {
    try {
      const c = await api(`/api/conversations/${id}`);
      if (state.convId !== id) return; // another one was opened meanwhile
      setTitle(c.title);
      $("empty").hidden = c.messages.length > 0;
      c.messages.forEach((m, i) => renderMessage(m, i === c.messages.length - 1));
      scrollDown(true);
    } catch {
      if (state.convId === id) go("");
    }
  }
  loadList();
}

// ---------------------------------------------------------------- sending + streaming
// `starter`: the text of a suggested question. Without it, the message is what's in the box.
async function send({ regenerate = false, starter = "" } = {}) {
  const content = starter || $("input").value.trim();
  if (state.abort || (!regenerate && !content)) return;
  const image = regenerate || starter ? "" : state.image;
  const abort = (state.abort = new AbortController());
  showBusy(true);

  let asked = null;
  if (regenerate) {
    const last = thread.lastElementChild;
    if (last?.matches(".msg.assistant")) last.remove();
  } else {
    asked = messageEl("user");
    userBody(asked.querySelector(".body"), content, image);
    if (!starter) { $("input").value = ""; onInput(); attach(""); }
  }
  thread.querySelectorAll(".unsent, .again, .timing").forEach((b) => b.remove()); // only the last answer has these
  const el = messageEl("assistant");
  const body = el.querySelector(".body");
  body.innerHTML = '<p class="thinking">Reading your message</p>';
  scrollDown(true);

  const sentAt = performance.now();
  let accepted = false, toolBlock = "", text = "", tokens = 0, firstAt = 0;
  const paint = () => { body.innerHTML = toolBlock + markdown(text); scrollDown(); };
  const timing = () => {
    if (!firstAt) return null;
    const write = performance.now() - firstAt; // a few tokens arrive too close together to time
    return { wait: firstAt - sentAt, write, rate: tokens >= 10 ? (tokens - 1) / (write / 1000) : 0 };
  };
  try {
    if (!state.convId) {
      const c = await api("/api/conversations", { method: "POST", body: JSON.stringify({ system: opt("system", "") }), signal: abort.signal });
      state.convId = c.id;
      history.replaceState(null, "", `#${c.id}`);
    }
    const r = await request(`/api/conversations/${state.convId}/messages`, {
      method: "POST",
      body: JSON.stringify({ content: regenerate ? "" : content, image, regenerate, tools: opt("tools", true), memory: opt("memory", true), temperature: opt("temp", 0.7) }),
      signal: abort.signal,
    });
    accepted = true; // the server has saved the message: from here on "Try again" can repeat it
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finished = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) { // one Server-Sent Event per blank-line-terminated block
        const ev = JSON.parse(buf.slice(0, cut).replace(/^data: /, ""));
        buf = buf.slice(cut + 2);
        if (ev.type === "tool") { toolBlock = toolHTML(ev); body.innerHTML = toolBlock + '<p class="thinking">Writing the answer</p>'; scrollDown(); }
        else if (ev.type === "token") {
          if (!firstAt) firstAt = performance.now();
          tokens++; text += ev.text; paint();
        } else if (ev.type === "error") throw new Error(ev.message);
        else if (ev.type === "done") { finished = true; tokens = ev.usage?.completion_tokens || tokens; }
      }
    }
    if (!finished) throw new Error("The connection closed before the answer was complete.");
    paint();
    addActions(el, { text, time: timing() });
  } catch (e) {
    if (e.name === "AbortError") {
      paint();
      addActions(el, { text, note: "You stopped this answer.", regenerate: accepted });
    } else if (accepted || regenerate) {
      paint();
      const down = e.message.startsWith("engine unreachable");
      addActions(el, { text, error: down ? "The engine isn't running. Start it, then try again." : `The answer failed: ${e.message}` });
    } else {
      // The message never reached the server: give it back instead of losing it.
      asked.remove();
      body.innerHTML = "";
      el.classList.add("unsent");
      addActions(el, { error: `Your message wasn't sent. ${e.message}`, regenerate: false });
      $("input").value = [content, $("input").value].filter(Boolean).join("\n\n"); // keep what was typed since
      onInput();
      if (image && !state.image) attach(image);
    }
    checkEngine();
  } finally {
    if (state.abort === abort) state.abort = null;
    if (!state.abort) showBusy(false);
    scrollDown();
    loadList();
  }
}

function showBusy(b) {
  thread.setAttribute("aria-busy", String(b));
  $("engine").classList.toggle("working", b);
  $("send").hidden = b;
  $("stop").hidden = !b;
}

// ---------------------------------------------------------------- pictures
function attach(dataURL) {
  state.image = dataURL;
  $("attached").hidden = !dataURL;
  if (dataURL) $("attachedImg").src = dataURL;
  else $("attachedImg").removeAttribute("src");
}

// Shrink to at most 1024 pixels a side: the model sees at most 512, and phone photos are many megabytes.
async function attachFile(file) {
  if (!file?.type.startsWith("image/") || $("attach").hidden) return;
  try {
    const bmp = await createImageBitmap(file);
    const k = Math.min(1, 1024 / Math.max(bmp.width, bmp.height));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(bmp.width * k));
    c.height = Math.max(1, Math.round(bmp.height * k));
    const g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); // JPEG has no see-through pixels
    g.drawImage(bmp, 0, 0, c.width, c.height);
    attach(c.toDataURL("image/jpeg", 0.9));
    $("input").focus();
  } catch { alert("This file can't be opened as a picture."); }
}

function onInput() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = t.scrollHeight + "px";
  $("send").disabled = !t.value.trim();
}

function showSidebar(open) {
  $("sidebar").classList.toggle("open", open);
  $("toggleSidebar").setAttribute("aria-expanded", String(open));
}

// ---------------------------------------------------------------- memory + settings
async function openMemory() {
  const ul = $("memoryList");
  const empty = () => (ul.innerHTML = '<li class="muted">Nothing yet. Mention something about yourself in a chat and it will show up here.</li>');
  ul.innerHTML = "";
  $("memoryDialog").showModal();
  let facts;
  try { facts = await api("/api/memory"); }
  catch (e) { ul.innerHTML = `<li class="error">${esc(e.message)}</li>`; return; }
  if (!facts.length) empty();
  for (const f of facts) {
    const li = document.createElement("li");
    const span = document.createElement("span");
    span.textContent = f.text;
    const b = button("Forget", async () => {
      try { await api(`/api/memory/${f.id}`, { method: "DELETE" }); }
      catch { b.textContent = "Couldn't forget it"; return; }
      li.remove();
      if (!ul.children.length) empty();
    });
    b.setAttribute("aria-label", `Forget: ${f.text}`);
    li.append(span, b);
    ul.appendChild(li);
  }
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
  start(); // a new API key may unlock the list and the model's name
});
$("setTemp").oninput = (e) => ($("tempValue").textContent = e.target.value);

// ---------------------------------------------------------------- wiring
$("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$("input").addEventListener("input", onInput);
$("attach").onclick = () => $("file").click();
$("file").onchange = (e) => { attachFile(e.target.files[0]); e.target.value = ""; };
$("detach").onclick = () => { attach(""); $("input").focus(); };
$("input").addEventListener("paste", (e) => {
  const file = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
  if (file && !$("attach").hidden) { e.preventDefault(); attachFile(file); }
});
for (const type of ["dragover", "drop"]) {
  document.addEventListener(type, (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault(); // otherwise the browser leaves the page to show the file
    if (type === "drop") attachFile(e.dataTransfer.files[0]);
  });
}
$("stop").onclick = () => { state.abort?.abort(); $("input").focus(); };
$("jump").onclick = () => scrollDown(true);
$("newChat").onclick = () => go("");
$("openMemory").onclick = openMemory;
$("openSettings").onclick = openSettings;
$("toggleSidebar").onclick = () => showSidebar(true);
$("scrim").onclick = () => showSidebar(false);
$("starters").addEventListener("click", (e) => { if (e.target.matches("button")) send({ starter: e.target.textContent }); });
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || document.querySelector("dialog[open]")) return; // Esc closes a dialog by itself
  if ($("sidebar").classList.contains("open")) showSidebar(false);
  else state.abort?.abort();
});
window.addEventListener("focus", checkEngine); // it may have stopped while nobody was looking
window.addEventListener("hashchange", () => openConversation(location.hash.slice(1)));

async function start() {
  loadList();
  const model = await api("/v1/models").then((m) => m.data[0], () => ({ id: "local" }));
  if (model.id !== "local") modelName = model.id; // "local" is the gateway's default, not a name
  $("attach").hidden = !model.vision;
  checkEngine();
}

openConversation(location.hash.slice(1));
start();
