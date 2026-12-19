// node --test server/webtest/markdown.test.mjs    (no packages needed; outside web/ so it isn't compiled into the gateway)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const box = vm.createContext({});
vm.runInContext(readFileSync(new URL("../web/markdown.js", import.meta.url), "utf8"), box);
const md = (s) => vm.runInContext("markdown", box)(s);

test("nothing the model writes becomes live HTML", () => {
  for (const s of ["<script>alert(1)</script>", "`<img src=x onerror=alert(1)>`", "| <b onclick=x> | b |\n|---|---|\n| <i> | 2 |", "```html\n<script>\n```", "- <svg onload=x>", "> <iframe>"]) {
    assert.doesNotMatch(md(s), /<(script|img|b |i>|svg|iframe)/, s);
  }
  assert.doesNotMatch(md('[x](javascript:alert(1)) [y](https://a.b/"onmouseover=alert(1))'), /href="javascript|"onmouseover/);
});

test("blank lines between items keep one list, deeper items nest", () => {
  assert.equal(md("1. a\n\n   - x\n   - y\n\n2. b"), "<ol><li>a<ul><li>x</li><li>y</li></ul></li><li>b</li></ol>");
  assert.equal(md("- a\n- b\n\ntext"), "<ul><li>a</li><li>b</li></ul><p>text</p>");
  assert.match(md("1. a\n```\ncode\n```\n2. b"), /<ol start="2"><li>b/); // interrupted by code: keep counting
  assert.equal(md("- a\n1. b"), "<ul><li>a</li></ul><ol><li>b</li></ol>");
});

test("tables, also ragged ones", () => {
  assert.match(md("| a | b |\n|---|:-:|\n| 1 | **2** |\n| 3 |"), /<th>a<\/th><th>b<\/th>.*<td>1<\/td><td><strong>2<\/strong><\/td>.*<td>3<\/td><td><\/td>/);
  assert.equal(md("a | b"), "<p>a | b</p>");
});

test("stars inside code and links are left alone", () => {
  assert.equal(md("`a*b*c` and *d*"), "<p><code>a*b*c</code> and <em>d</em></p>");
  assert.match(md("[t](https://x.y/*a*b)"), /href="https:\/\/x\.y\/\*a\*b"/);
});

test("every prefix of a streamed answer renders", () => {
  const s = "## T\n\n1. a\n   - b\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```rust\nlet x = 1;\n```\n> q\n\n---\n[l](https://x.y)";
  for (let n = 0; n <= s.length; n++) md(s.slice(0, n));
  assert.match(md("```rust\nlet x"), /<span>rust<\/span>.*<code>let x<\/code>/);
});
