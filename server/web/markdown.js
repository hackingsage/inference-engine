// A small Markdown subset -> HTML. Tested by ../webtest/markdown.test.mjs.
"use strict";

// Model output is untrusted: escape EVERYTHING first, then add tags of our own. Nothing the model
// writes can become a <script> or an attribute.
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function inline(s) {
  // Finished pieces (code, links) wait in `kept` so that a * inside them isn't taken for emphasis.
  const kept = [];
  const keep = (html) => `\0${kept.push(html) - 1}\0`;
  return s
    .replace(/`([^`]+)`/g, (_, code) => keep(`<code>${code}</code>`))
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, text, url) => keep(`<a href="${url}" target="_blank" rel="noopener noreferrer">`) + text + "</a>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\0(\d+)\0/g, (_, i) => kept[i]);
}

const ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const RULE = /^\s*([-*_])\s*(\1\s*){2,}$/;
const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/;
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));

// The list starting at lines[i], with the deeper-indented lists inside it. Returns [html, next i].
function list(lines, i) {
  const [, indent, mark] = lines[i].match(ITEM);
  const base = indent.length;
  const ordered = /\d/.test(mark);
  const items = [];
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (m) {
      if (m[1].length > base + 1) {
        const [sub, next] = list(lines, i);
        items[items.length - 1] += sub;
        i = next;
        continue;
      }
      if (m[1].length < base || /\d/.test(m[2]) !== ordered) break;
      items.push(inline(m[3]));
    } else if (lines[i].trim() === "") {
      // A blank line ends the list, unless another item follows it.
      let next = i;
      while (next < lines.length && lines[next].trim() === "") next++;
      if (next === lines.length || !ITEM.test(lines[next])) break;
      i = next;
      continue;
    } else if (/^\s{2,}/.test(lines[i]) && !lines[i].trim().startsWith("```")) {
      items[items.length - 1] += "<br>" + inline(lines[i].trim());
    } else break;
    i++;
  }
  const tag = ordered ? "ol" : "ul";
  const start = ordered && parseInt(mark) !== 1 ? ` start="${parseInt(mark)}"` : "";
  return [`<${tag}${start}>${items.map((t) => `<li>${t}</li>`).join("")}</${tag}>`, i];
}

function markdown(src) {
  const lines = esc(src.replaceAll("\0", "")).split("\n");
  const out = [];
  let para = [];
  const flush = () => { if (para.length) out.push(`<p>${inline(para.join("<br>"))}</p>`); para = []; };
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*```\s*([\w+#-]*)/);
    const h = line.match(/^(#{1,6})\s+(.*)/);
    if (fence) {
      flush();
      const code = [];
      while (++i < lines.length && !lines[i].trim().startsWith("```")) code.push(lines[i]); // still streaming: show what we have
      i++;
      out.push(`<div class="code"><div class="code-head"><span>${fence[1] || "text"}</span><button type="button" data-copy>Copy</button></div><pre tabindex="0"><code>${code.join("\n")}</code></pre></div>`);
    } else if (h) {
      flush(); i++;
      const tag = h[1].length < 3 ? "h3" : "h4";
      out.push(`<${tag}>${inline(h[2])}</${tag}>`);
    } else if (RULE.test(line)) {
      flush(); i++;
      out.push("<hr>");
    } else if (ITEM.test(line)) {
      flush();
      const [html, next] = list(lines, i);
      out.push(html);
      i = next;
    } else if (line.includes("|") && TABLE_RULE.test(lines[i + 1] || "")) {
      flush();
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) rows.push(cells(lines[i]));
      const tr = (row, tag) => `<tr>${head.map((_, c) => `<${tag}>${row[c] ?? ""}</${tag}>`).join("")}</tr>`;
      out.push(`<div class="table" tabindex="0"><table><thead>${tr(head, "th")}</thead><tbody>${rows.map((r) => tr(r, "td")).join("")}</tbody></table></div>`);
    } else if (line.startsWith("&gt;")) {
      flush();
      const quote = [];
      for (; i < lines.length && lines[i].startsWith("&gt;"); i++) quote.push(lines[i].replace(/^&gt;\s?/, ""));
      out.push(`<blockquote>${inline(quote.join("<br>"))}</blockquote>`);
    } else {
      if (line.trim() === "") flush();
      else para.push(line);
      i++;
    }
  }
  flush();
  return out.join("");
}
