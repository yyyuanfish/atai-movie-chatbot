"use strict";
const $ = (selector) => document.querySelector(selector);
const create = (tag, content, cssClass) => {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (cssClass) node.className = cssClass;
  return node;
};

const labels = {
  FACTUAL: "Film graph", "REC.": "Recommendations", STORY: "Story notes",
  RAG: "Document search", GUARDRAILS: "MovieQA", LLM: "Language model"
};
const chat = $("#chat");
const input = $("#question");
const modal = $("dialog");
const search = $("#filter");
const send = $("#send");
let session = crypto.randomUUID();
let films = [];
let waiting = false;

for (const [cx, cy, r] of [[267, 101, 12], [323, 98, 14]]) {
  for (let i = 0; i < 5; i++) {
    const angle = i * Math.PI * 2 / 5;
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", cx + Math.sin(angle) * r);
    dot.setAttribute("cy", cy + Math.cos(angle) * r);
    dot.setAttribute("r", 5);
    dot.setAttribute("fill", "#352337");
    $("#holes").append(dot);
  }
}

function updateInput() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
  send.disabled = waiting || !input.value.trim();
}
input.addEventListener("input", updateInput);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

function detail(name, text) {
  const panel = create("details");
  panel.append(create("summary", name), create("pre", text));
  return panel;
}
function scrollToEnd() {
  window.scrollTo(0, document.documentElement.scrollHeight);
}
async function ask(question) {
  const message = question.trim();
  if (!message || waiting) return;
  const current = session;
  waiting = true;
  input.value = "";
  updateInput();
  $("#intro").hidden = true;
  chat.hidden = false;
  const reply = create("article", "Looking that up…");
  chat.append(create("article", message, "user"), reply);
  scrollToEnd();
  try {
    const response = await fetch("/api/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({session: current, message})
    });
    const data = await response.json();
    if (current !== session) return;
    if (!response.ok) {
      reply.textContent = data.error || "Please try again.";
      return;
    }
    const heading = create("div", data.labels.map(label => labels[label] || label).join(" · "), "tag");
    reply.replaceChildren(heading, document.createTextNode(data.text));
    if (data.query) reply.append(detail("View SPARQL", data.query));
    for (const item of data.evidence) reply.append(detail(item.source, item.quote));
  } catch {
    reply.textContent = "The local server is unreachable. Check that MovieQA is running, then try again.";
  } finally {
    if (current === session) {
      waiting = false;
      updateInput();
      scrollToEnd();
    }
  }
}

$("form").addEventListener("submit", event => {
  event.preventDefault();
  ask(input.value);
});
$("#reset").addEventListener("click", () => {
  session = crypto.randomUUID();
  waiting = false;
  chat.replaceChildren();
  chat.hidden = true;
  $("#intro").hidden = false;
  input.value = "";
  updateInput();
  window.scrollTo(0, 0);
});
for (const button of document.querySelectorAll("#suggestions button")) {
  button.addEventListener("click", () => ask(button.querySelector("strong").textContent));
}

function renderFilms() {
  const key = search.value.toLowerCase().trim();
  const results = films.filter(([title, year]) => (title + " " + (year || "")).toLowerCase().includes(key));
  $("#count").textContent = results.length.toLocaleString("en") + " matches · Pick a title to draft a question";
  const list = $("#results");
  list.replaceChildren();
  for (const [title, year] of results) {
    const row = create("button", title);
    row.append(create("span", String(year || "—")));
    row.addEventListener("click", () => {
      modal.close();
      input.value = 'Who directed "' + title + '"?';
      updateInput();
      input.focus();
      input.select();
    });
    list.append(row);
  }
  list.scrollTop = 0;
}
search.addEventListener("input", renderFilms);
$("#library").addEventListener("click", () => {
  search.value = "";
  renderFilms();
  modal.showModal();
  search.focus();
});
$("#close").addEventListener("click", () => modal.close());
fetch("/api/catalog").then(response => response.json()).then(data => {
  films = data.films;
  $("#status").textContent = data.model ? "Local model configured" : "Running locally";
  $("#status").classList.add("ready");
  $("#summary").textContent = films.length.toLocaleString("en") + " films  ·  " +
    data.triples.toLocaleString("en") + (data.customGraph ? " graph triples" : " Wikidata triples");
  if (data.customGraph && films.length) {
    $("[data-kind=fact] strong").textContent = 'Who directed "' + (films.find(([name]) => /^[A-Za-z ]+$/.test(name)) || films[0])[0] + '"?';
    $("[data-kind=rec] strong").textContent = "Can you recommend a movie?";
  }
  if (data.customDocs) {
    $("[data-kind=docs] strong").textContent = "What is human oversight in AI?";
    $("[data-kind=docs] span").firstChild.nodeValue = "Documents";
  }
}).catch(() => {
  $("#status").textContent = "Offline";
  $("#summary").textContent = "Check the local server and refresh this page.";
});
