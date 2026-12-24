"use strict";
const $ = (id) => document.getElementById(id);
const SESSION = (() => { try { let s = localStorage.getItem("sid"); if (!s) { s = Math.random().toString(36).slice(2); localStorage.setItem("sid", s); } return s; } catch (e) { return "anon"; } })();
let transcript = [];

function save() { try { localStorage.setItem("chat", JSON.stringify(transcript.slice(-60))); } catch (e) { /* ignore */ } }
function scroll() { const l = $("log"); l.scrollTop = l.scrollHeight; }

function addMessage(who, text, opts = {}) {
  const row = document.createElement("div");
  row.className = "row " + who;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (opts.question) { const q = document.createElement("span"); q.className = "q"; q.textContent = opts.question; bubble.append(q); }
  bubble.append(document.createTextNode(text));
  row.append(bubble);
  if (who === "bot" && opts.id && opts.feedback) {
    const fb = document.createElement("div");
    fb.className = "fb";
    fb.innerHTML = '<span class="conf"></span>';
    fb.firstChild.textContent = opts.conf ? `confidence ${Math.round(opts.conf * 100)}%` : "";
    [["\u{1F44D}", true], ["\u{1F44E}", false]].forEach(([label, val]) => {
      const b = document.createElement("button");
      b.textContent = label; b.setAttribute("aria-label", val ? "Helpful" : "Not helpful");
      b.onclick = async () => {
        await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: opts.id, helpful: val }) });
        fb.querySelectorAll("button").forEach((x) => x.classList.remove("done")); b.classList.add("done");
      };
      fb.append(b);
    });
    row.append(fb);
  }
  $("log").append(row); scroll();
  if (!opts.restore) { transcript.push({ who, text, question: opts.question }); save(); }
  return row;
}

function setChips(items) {
  $("chips").innerHTML = "";
  items.forEach((t) => { const b = document.createElement("button"); b.textContent = t; b.onclick = () => send(t); $("chips").append(b); });
}

async function send(text) {
  text = (text || $("msg").value).trim();
  if (!text) return;
  $("msg").value = ""; setChips([]);
  addMessage("user", text);
  const typing = addMessage("bot", "", { restore: true });
  typing.firstChild.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text, session: SESSION }) });
    const data = await res.json();
    typing.remove();
    if (!res.ok) { addMessage("bot", data.error || "Something went wrong."); return; }
    let answer = data.answer;
    if (data.type === "clarify") answer = "I think you're asking about this:\n\n" + answer;
    addMessage("bot", answer, { question: data.matched_question, id: data.id, conf: data.confidence, feedback: data.type !== "smalltalk" });
    setChips([...(data.suggestions || []), ...(data.related || [])].slice(0, 4));
  } catch (e) {
    typing.remove(); addMessage("bot", "I can't reach the server right now. Please try again.");
  }
}

async function loadTopics() {
  try {
    const cats = await (await fetch("/api/faqs")).json();
    for (const [name, items] of Object.entries(cats)) {
      const div = document.createElement("div"); div.className = "cat";
      const h = document.createElement("h3"); h.textContent = name; div.append(h);
      items.forEach((it) => { const b = document.createElement("button"); b.textContent = it.question; b.onclick = () => send(it.question); div.append(b); });
      $("topics").append(div);
    }
  } catch (e) { /* sidebar is optional */ }
}

function start(restore) {
  $("log").innerHTML = ""; transcript = [];
  let saved = [];
  try { saved = restore ? JSON.parse(localStorage.getItem("chat") || "[]") : []; } catch (e) { saved = []; }
  if (saved.length) { saved.forEach((m) => addMessage(m.who, m.text, { question: m.question, restore: true })); transcript = saved; }
  else { addMessage("bot", "Hi! I'm the ShopEase assistant. Ask me anything about orders, shipping, returns, payments or your account."); setChips(["How can I track my order?", "What is your return policy?", "Which payment methods do you accept?"]); }
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("resetBtn").onclick = () => { try { localStorage.removeItem("chat"); } catch (e) { /* ignore */ } start(false); };
$("themeBtn").onclick = () => { const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t; try { localStorage.setItem("theme", t); } catch (e) { /* ignore */ } };
try { document.documentElement.dataset.theme = localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); } catch (e) { /* ignore */ }
loadTopics(); start(true);
