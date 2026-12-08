const at = (id) => document.getElementById(id);

const ui = {
  workspace: at("workspace"),
  hero: at("hero"),
  analysis: at("analysis"),
  transcript: at("transcript"),
  chatScroll: at("chat-scroll"),
  runStatus: at("run-status"),
  traceList: at("trace-list"),
  traceEmpty: at("trace-empty"),
  traceCount: at("trace-count"),
  tracePanel: at("trace-panel"),
  modeLabel: at("mode-label"),
  modeDot: at("mode-dot"),
  modeNote: at("mode-note"),
  composer: at("composer"),
  question: at("question"),
  fileInput: at("file-input"),
  fileButton: at("file-button"),
  attachment: at("attachment"),
  attachmentImage: at("attachment-image"),
  attachmentName: at("attachment-name"),
  removeFile: at("remove-file"),
  send: at("send-button"),
  stop: at("stop-button"),
  formError: at("form-error"),
  newAnalysis: at("new-analysis"),
  traceLink: at("trace-link"),
  replayPicker: at("replay-picker"),
  replayControl: at("replay-control"),
  demoSection: at("demo-section"),
  demos: [...document.querySelectorAll("[data-demo]")],
  prompts: [...document.querySelectorAll("[data-prompt]")],
};

const DEFAULT_QUESTION = "What is this medicine, and has it been recalled?";
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const CASE_LABELS = {
  "allegra-package": "Allegra · verified label",
  "wrong-strength": "Dolo 650 · wrong strength",
  "confirmed-recall-lot": "Systane · recalled lot",
  "recall-lot-unreadable": "Systane · lot missing",
  "generic-fallback": "Allegra · generic fallback",
  "no-label-match": "Saridon · no label match",
  "non-medicine": "Candy wrapper · non-medicine",
  "unreadable": "Unreadable photo",
};
const TOOL_LABELS = {
  lookup_drug_label: "Look up drug label",
  check_recalls: "Check FDA recalls",
};
const TOOL_STATES = {
  working: ["Running", "neutral"],
  found: ["Found", "success"],
  empty: ["Empty", "neutral"],
  mismatch: ["Mismatch", "warning"],
  ambiguous: ["Inconclusive", "warning"],
  outside_scope: ["Outside scope", "warning"],
  error: ["Error", "error"],
};
const ANSWER_STATES = {
  identified: ["Verified label", "success"],
  mismatch: ["Package mismatch", "warning"],
  empty: ["No matching label", "neutral"],
  ambiguous: ["Inconclusive", "warning"],
  outside_scope: ["Outside supported scope", "warning"],
  error: ["Lookup error", "error"],
  non_medicine: ["Non-medicine image", "neutral"],
  unreadable: ["Package unreadable", "warning"],
};
const SOURCE_HOSTS = new Set(["dailymed.nlm.nih.gov", "api.fda.gov", "www.fda.gov"]);

const state = {
  health: null,
  conversationId: null,
  file: null,
  previewUrl: null,
  activeRun: null,
  trace: new Map(),
  chatImages: new Set(),
};

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content != null) node.textContent = content;
  return node;
}

function pill(text, tone) {
  const node = element("span", "pill", text);
  node.dataset.tone = tone;
  return node;
}

function details(values) {
  const grid = element("dl", "detail-grid");
  for (const [key, value] of values) {
    if (value == null || value === "") continue;
    const row = element("div");
    row.append(element("dt", null, key), element("dd", null, value));
    grid.append(row);
  }
  return grid;
}

function sectionText(parent, title, values) {
  const lines = Array.isArray(values) ? values.filter(Boolean) : [];
  if (!lines.length) return;
  parent.append(element("h4", null, title));
  const list = element("ul", "result-list");
  for (const line of lines) list.append(element("li", null, line));
  parent.append(list);
}

function sourceLink(parent, href, text) {
  if (!href) return;
  try {
    const url = new URL(href);
    if (url.protocol !== "https:" || !SOURCE_HOSTS.has(url.host) || url.username || url.password) return;
    const link = element("a", "source-link", text);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    parent.append(link);
  } catch {
    // A malformed source should never make the verified evidence unreadable.
  }
}

const ingredientText = (items) => (items || []).map(({name, strength}) =>
  [name, displayStrength(strength)].filter(Boolean).join(" ")).filter(Boolean).join(", ");

function displayStrength(strength) {
  return typeof strength === "string" ? strength.replace(/\s*\/\s*1$/, "") : strength;
}

function renderReading(parent, reading) {
  const values = details([
    ["Brand", reading.brand], ["Generic name", reading.generic],
    ["Strength", reading.strength], ["Manufacturer / labeler", reading.manufacturer],
    ["Package NDC", reading.package_ndc], ["Package size", reading.package_size],
    ["Lot", reading.lot], ["Printed ingredients", ingredientText(reading.ingredients)],
  ]);
  const card = element("section", "result-card");
  card.append(element("h3", null, reading.data_mode === "replay" ? "Replay transcription" : "Photo transcription"));
  if (values.childElementCount) card.append(values);
  else {
    const message = reading.kind === "non_medicine"
      ? "The input was classified as a non-medicine image."
      : "No usable package details were transcribed.";
    card.append(element("p", "result-note", message));
  }
  parent.append(card);
}

function productDetails(product, strength) {
  return details([
    ["Product", product.brand], ["Ingredient", product.generic],
    ["Strength", strength || ingredientText(product.active_ingredients)],
    ["Manufacturer / labeler", product.manufacturer], ["Package NDC", product.package_ndc],
  ]);
}

function renderCandidates(parent, candidates, status, reading) {
  if (!candidates?.length) return;
  if (status === "mismatch" && reading) {
    const comparison = element("div", "compare-grid");
    const photographed = element("section", "result-card");
    photographed.append(
      element("h4", null, reading.data_mode === "replay" ? "Demo transcription" : "Uploaded package"),
      productDetails(reading, reading.strength),
    );
    const candidate = element("section", "result-card");
    candidate.append(element("h4", null, "Candidate label"), productDetails(candidates[0]));
    comparison.append(photographed, candidate);
    parent.append(comparison);
  }
  const remaining = status === "mismatch" && reading ? candidates.slice(1) : candidates;
  if (!remaining.length) return;
  const disclosure = element("details", "result-disclosure");
  disclosure.append(element("summary", null, "Other candidate labels"));
  for (const candidate of remaining) disclosure.append(productDetails(candidate));
  parent.append(disclosure);
}

function renderRecall(parent, result) {
  if (!result) return;
  const card = element("section", "result-card");
  card.append(element("h4", null, "Recall search"));
  if (result.coverage) {
    const {source, from, through} = result.coverage;
    card.append(element("p", "result-note", [source, from && through ? from + " to " + through : ""].filter(Boolean).join(" · ")));
  }
  if (result.status === "error") {
    card.append(element("p", null, result.message || "Recall records could not be retrieved."));
  } else if (result.status === "empty") {
    card.append(pill("No matching records found", "neutral"));
  }
  for (const record of result.recalls || []) {
    const item = element("details", "result-disclosure");
    const match = record.package_match && record.lot_match === "match";
    item.open = match;
    item.append(
      element("summary", null, (record.recall_number || "FDA record") + (match ? " · lot matched" : " · lot unverified")),
      details([
        ["Initiated", record.date], ["Classification", record.classification],
        ["Status", record.status], ["Reason", record.reason], ["Lot information", record.lot_information],
      ]),
    );
    sourceLink(item, record.source_url, "View FDA recall record");
    card.append(item);
  }
  if (result.truncated) card.append(element("p", "result-note", "Additional records matched this search."));
  parent.append(card);
}

function renderAnswer(run, answer) {
  const atBottom = nearBottom();
  run.reply.turn.dataset.status = answer.status === "error" ? "error" : "complete";
  run.reply.message.textContent = answer.message || "I couldn’t find a label-backed answer to that question.";

  const sources = element("div", "chat-sources");
  sourceLink(sources, answer.label?.source_url, "Official drug label");
  const matched = (answer.recall_check?.recalls || []).filter((record) => record.package_match && record.lot_match === "match");
  for (const record of matched) sourceLink(sources, record.source_url, record.recall_number || "FDA recall record");
  if (sources.childElementCount) run.reply.content.append(sources);

  const evidence = element("details", "chat-evidence");
  evidence.append(element("summary", null, "View label and lookup details"));
  const body = element("div", "chat-evidence-body");
  if (run.reading) renderReading(body, run.reading);
  const status = matched.length ? ["Recalled lot matched", "warning"] : ANSWER_STATES[answer.status];
  if (answer.label) {
    const label = answer.label;
    const card = element("section", "result-card");
    if (status) card.append(pill(...status));
    card.append(productDetails(label));
    sectionText(card, "Purpose", label.purpose);
    sectionText(card, "Uses", label.uses);
    if (label.warnings?.length) {
      const warnings = element("details", "result-disclosure");
      warnings.append(element("summary", null, "Label warnings"));
      sectionText(warnings, "Warnings from the label", label.warnings);
      card.append(warnings);
    }
    body.append(card);
  }
  renderCandidates(body, answer.candidates, answer.status, run.reading);
  renderRecall(body, answer.recall_check);
  if (body.childElementCount) {
    if (run.reading?.data_mode === "replay" || state.health?.mode === "replay") {
      body.append(element("p", "result-note", "Replay uses saved records and scripted responses."));
    }
    evidence.append(body);
    run.reply.content.append(evidence);
  }
  ui.workspace.dataset.state = answer.status === "error" ? "error" : "complete";
  setRunStatus(answer.status === "error" ? "Lookup error" : "Ready for a follow-up", answer.status === "error" ? "error" : "neutral");
  if (!state.trace.size) {
    const hint = answer.label ? "This reply reused the verified label in this chat." : "There were no tool calls for this reply.";
    setEmptyTrace("No tools called", hint);
  }
  if (atBottom) scrollChatToBottom();
}

function traceBlock(title, value) {
  const block = element("section", "trace-block");
  block.append(element("h4", null, title), element("pre", null, JSON.stringify(value, null, 2)));
  return block;
}

function renderTrace(data, finished) {
  let row = state.trace.get(data.id);
  if (!row) {
    row = element("details", "trace-item");
    const summary = element("summary");
    const name = element("span", "trace-name");
    name.append(
      element("span", "trace-step", String(data.id).padStart(2, "0")),
      element("span", "trace-tool", TOOL_LABELS[data.tool] || data.tool),
    );
    summary.append(name, element("span", "trace-time"), element("span", "trace-status pill"));
    const body = element("div", "trace-body");
    body.append(element("code", "trace-id", data.tool), traceBlock("Inputs", data.inputs));
    row.append(summary, body);
    state.trace.set(data.id, row);
    ui.traceList.append(row);
  }
  const [label, tone] = TOOL_STATES[finished ? data.result.status : "working"] || ["Complete", "neutral"];
  const status = row.querySelector(".trace-status");
  status.textContent = label;
  status.dataset.tone = tone;
  row.dataset.status = finished ? data.result.status : "working";
  if (finished) {
    row.querySelector(".trace-time").textContent = data.elapsed_ms + " ms";
    row.querySelector(".trace-body").append(traceBlock(data.result.status === "error" ? "Error" : "Result", data.result));
  }
  ui.traceCount.textContent = String(state.trace.size);
  ui.traceEmpty.hidden = true;
}

function markPendingTrace(label, tone) {
  for (const row of state.trace.values()) {
    if (row.dataset.status !== "working") continue;
    const status = row.querySelector(".trace-status");
    status.textContent = label;
    status.dataset.tone = tone;
    row.dataset.status = label.toLowerCase();
  }
}

function setRunStatus(message, tone = "neutral") {
  ui.runStatus.textContent = message;
  ui.runStatus.dataset.tone = tone;
}

function formError(message = "") {
  ui.formError.textContent = message;
  ui.formError.hidden = !message;
}

function setEmptyTrace(title, hint) {
  ui.traceEmpty.querySelector("h3").textContent = title;
  ui.traceEmpty.querySelector("p").textContent = hint;
}

function nearBottom() {
  const {scrollHeight, scrollTop, clientHeight} = ui.chatScroll;
  return scrollHeight - scrollTop - clientHeight < 64;
}

function scrollChatToBottom() {
  ui.chatScroll.scrollTop = ui.chatScroll.scrollHeight;
}

function appendReply(question) {
  const userTurn = element("article", "chat-turn");
  userTurn.dataset.role = "user";
  userTurn.setAttribute("aria-label", "You");
  const userContent = element("div", "chat-user-content");
  userContent.append(element("p", "chat-question", question));
  userTurn.append(userContent);

  const assistantTurn = element("article", "chat-turn");
  assistantTurn.dataset.role = "assistant";
  assistantTurn.dataset.status = "working";
  assistantTurn.setAttribute("aria-label", "MedCoAI");
  const avatar = element("span", "chat-avatar");
  avatar.setAttribute("aria-hidden", "true");
  avatar.append(element("i"), element("i"));
  const content = element("div", "chat-reply");
  const message = element("p", "chat-text", "Thinking…");
  content.append(element("p", "chat-speaker", "MedCoAI"), message);
  assistantTurn.append(avatar, content);
  ui.transcript.append(userTurn, assistantTurn);
  scrollChatToBottom();
  return {turn: assistantTurn, userContent, content, message};
}

function showSentPhoto(reply, file) {
  const preview = element("img", "chat-image");
  preview.alt = "";
  preview.loading = "lazy";
  preview.src = URL.createObjectURL(file);
  state.chatImages.add(preview.src);
  const attachment = element("div", "chat-sent-photo");
  attachment.append(preview, element("span", "chat-file-name", file.name));
  reply.userContent.prepend(attachment);
  scrollChatToBottom();
}

function updateControls() {
  const busy = Boolean(state.activeRun);
  const available = state.health?.mode === "replay" || state.health?.vision_configured;
  ui.send.disabled = !available || busy || !ui.question.value.trim()
    || (state.health?.mode === "replay" && state.file && !ui.replayPicker.value);
  ui.send.hidden = busy;
  ui.stop.hidden = !busy;
  ui.fileButton.disabled = busy;
  ui.fileInput.disabled = busy;
  ui.removeFile.disabled = busy;
  ui.replayControl.hidden = state.health?.mode !== "replay" || !state.file;
  ui.replayPicker.disabled = busy;
  ui.question.placeholder = state.conversationId ? "Ask a follow-up…" : "Ask about a medicine…";
  ui.composer.setAttribute("aria-busy", String(busy));
  for (const button of ui.demos) button.disabled = busy || !state.health;
  for (const button of ui.prompts) button.disabled = busy;
}

function attachFile(file, inheritedCase = "") {
  if (file && (!file.size || file.size > MAX_IMAGE_BYTES)) {
    throw new Error("Choose a package image up to 8 MB.");
  }
  if (file && !(file.type ? /^image\/(?:jpeg|png|webp)$/.test(file.type) : /\.(?:jpe?g|png|webp)$/i.test(file.name))) {
    throw new Error("Choose a JPEG, PNG, or WebP package image.");
  }
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.file = file;
  state.previewUrl = file ? URL.createObjectURL(file) : null;
  ui.attachment.hidden = !file;
  if (file) ui.attachmentImage.src = state.previewUrl;
  else ui.attachmentImage.removeAttribute("src");
  ui.attachmentName.textContent = file?.name || "";
  ui.fileInput.value = "";
  ui.replayPicker.value = inheritedCase;
  formError();
  updateControls();
}

function receiveFile(file) {
  if (!file || state.activeRun) return;
  try {
    attachFile(file);
  } catch (error) {
    formError(error.message);
  }
}

function clearTrace() {
  state.trace.clear();
  ui.traceList.replaceChildren();
  ui.traceCount.textContent = "0";
  ui.traceEmpty.hidden = false;
  setEmptyTrace("Waiting for analysis", "Tool calls for the latest reply appear here.");
}

function resetAnalysisView() {
  clearTrace();
  state.conversationId = null;
  for (const url of state.chatImages) URL.revokeObjectURL(url);
  state.chatImages.clear();
  ui.transcript.replaceChildren();
  ui.hero.hidden = false;
  ui.analysis.hidden = true;
  ui.workspace.dataset.state = "idle";
  setRunStatus("Ready");
}

async function readEvents(response, receive) {
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(typeof payload?.detail === "string" ? payload.detail : "The analysis request failed. Please try again.");
  }
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
    throw new Error("The server did not return an analysis stream.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let answered = false;
  function dispatch(block) {
    const lines = block.split(/\r?\n/);
    const type = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
    const data = lines.filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).replace(/^ /, "")).join("\n");
    if (!type || !data) return;
    const payload = JSON.parse(data);
    if (type === "error") throw new Error(payload.message || "Analysis could not be completed.");
    receive(type, payload);
    if (type === "answer") answered = true;
  }

  try {
    while (true) {
      const {done, value} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      let next;
      while ((next = /\r?\n\r?\n/.exec(buffer))) {
        dispatch(buffer.slice(0, next.index));
        buffer = buffer.slice(next.index + next[0].length);
      }
      if (done) break;
    }
    if (buffer.trim()) dispatch(buffer);
    if (!answered) throw new Error("The analysis ended before an answer arrived. Please try again.");
  } finally {
    if (!answered) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function receiveEvent(run, type, payload) {
  if (type === "session") {
    if (typeof payload.conversation_id === "string") state.conversationId = payload.conversation_id;
  } else if (type === "reading") {
    run.reading = payload;
    setRunStatus("Package read");
  } else if (type === "tool_start" || type === "tool_result") {
    const finished = type === "tool_result";
    renderTrace(payload, finished);
    if (!finished) setRunStatus(TOOL_LABELS[payload.tool] || payload.tool);
  } else if (type === "answer") {
    renderAnswer(run, payload);
  }
}

async function sendMessage(demoCase = "") {
  if (state.activeRun || !state.health) return;
  const replay = state.health.mode === "replay";
  const selectedCase = demoCase || ui.replayPicker.value;
  const question = demoCase ? DEFAULT_QUESTION : ui.question.value.trim();
  if (!question || (replay && (demoCase || state.file) && !selectedCase)) return;
  if (!replay && !state.health.vision_configured) return;

  const controller = new AbortController();
  const {signal} = controller;
  ui.workspace.dataset.state = "working";
  ui.hero.hidden = true;
  ui.analysis.hidden = false;
  const run = {controller, reading: null, reply: appendReply(question)};
  state.activeRun = run;
  formError();
  clearTrace();
  ui.question.value = "";
  setRunStatus(demoCase ? "Loading example" : state.file ? "Reading the package" : "Thinking");
  updateControls();

  try {
    let file = state.file;
    if (demoCase) {
      file = null;
      const image = await fetch("/demo-images/" + encodeURIComponent(demoCase), {signal});
      if (!image.ok) throw new Error("The selected demo image is unavailable. Please try again.");
      const blob = await image.blob();
      if (signal.aborted) return;
      const extension = blob.type === "image/jpeg" ? "jpg" : blob.type === "image/webp" ? "webp" : "png";
      file = new File([blob], demoCase + "." + extension, {type: blob.type});
      setRunStatus("Loading saved transcription");
    }
    const form = new FormData();
    form.set("question", question);
    if (state.conversationId) form.set("conversation_id", state.conversationId);
    if (file) {
      showSentPhoto(run.reply, file);
      form.set("image", file);
      if (replay) form.set("replay_case", selectedCase);
    }
    const response = await fetch("/chat", {method: "POST", body: form, signal});
    await readEvents(response, (type, payload) => {
      if (state.activeRun === run && !signal.aborted) receiveEvent(run, type, payload);
    });
    if (state.activeRun === run && !signal.aborted) attachFile(null);
  } catch (error) {
    if (state.activeRun !== run) return;
    if (!ui.question.value.trim()) ui.question.value = question;
    if (signal.aborted) {
      markPendingTrace("Stopped", "neutral");
      ui.workspace.dataset.state = "complete";
      run.reply.turn.dataset.status = "stopped";
      run.reply.message.textContent = "Response stopped. You can send the question again when you're ready.";
      setRunStatus("Response stopped");
    } else {
      markPendingTrace("Interrupted", "error");
      ui.workspace.dataset.state = "error";
      run.reply.turn.dataset.status = "error";
      run.reply.message.textContent = error.message || "I couldn’t finish that reply. Please try again.";
      setRunStatus("Response interrupted", "error");
    }
  } finally {
    if (state.activeRun === run) {
      state.activeRun = null;
      updateControls();
    }
  }
}

async function connect() {
  updateControls();
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("The backend did not respond.");
    state.health = await response.json();
    const replay = state.health.mode === "replay";
    const available = replay || state.health.vision_configured;
    ui.modeLabel.textContent = replay ? "Replay mode" : available ? "Live vision" : "Live vision unavailable";
    ui.modeDot.dataset.mode = available ? state.health.mode : "unavailable";
    ui.modeNote.textContent = replay
      ? "Replay uses saved records. Choose a replay case when attaching a photo."
      : available
        ? "Gemini processes medicine photos and questions."
        : "Live vision needs a Gemini key on the server.";
    ui.demoSection.hidden = !replay;
    const cases = new Set(state.health.replay_cases);
    ui.replayPicker.replaceChildren(new Option("Choose a replay case", ""));
    for (const id of cases) ui.replayPicker.add(new Option(CASE_LABELS[id] || id, id));
    for (const button of ui.demos) button.hidden = !cases.has(button.dataset.demo);
  } catch {
    ui.modeLabel.textContent = "Disconnected";
    ui.modeDot.dataset.mode = "unavailable";
    ui.modeNote.textContent = "The MedCoAI backend could not be reached. Reload to reconnect.";
  } finally {
    updateControls();
  }
}

ui.fileButton.addEventListener("click", () => ui.fileInput.click());
ui.fileInput.addEventListener("change", () => receiveFile(ui.fileInput.files[0]));
ui.removeFile.addEventListener("click", () => attachFile(null));
ui.question.addEventListener("input", updateControls);
ui.replayPicker.addEventListener("change", updateControls);
ui.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendMessage();
});
ui.stop.addEventListener("click", () => state.activeRun?.controller.abort());
function startNewChat(event) {
  event.preventDefault();
  state.activeRun?.controller.abort();
  state.activeRun = null;
  resetAnalysisView();
  attachFile(null);
  ui.question.value = "";
  updateControls();
  ui.question.focus();
}

function focusTrace(event) {
  event.preventDefault();
  ui.tracePanel.scrollIntoView({block: "start"});
  ui.tracePanel.focus({preventScroll: true});
}

ui.newAnalysis.addEventListener("click", startNewChat);
ui.traceLink.addEventListener("click", focusTrace);
document.querySelector('.compact-chat-actions a[href="/"]')?.addEventListener("click", startNewChat);
document.querySelector('.compact-chat-actions a[href="#trace-panel"]')?.addEventListener("click", focusTrace);
ui.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !ui.send.disabled) {
    event.preventDefault();
    ui.composer.requestSubmit();
  }
});
for (const button of ui.demos) {
  button.addEventListener("click", () => void sendMessage(button.dataset.demo));
}
for (const button of ui.prompts) {
  button.addEventListener("click", () => {
    ui.question.value = button.dataset.prompt;
    updateControls();
    ui.question.focus();
  });
}
document.addEventListener("paste", (event) => {
  const file = [...(event.clipboardData?.items || [])].find((item) => item.type.startsWith("image/"))?.getAsFile();
  if (!file || state.activeRun) return;
  event.preventDefault();
  receiveFile(file);
});
let dragDepth = 0;
ui.composer.addEventListener("dragenter", (event) => {
  if (![...event.dataTransfer.types].includes("Files")) return;
  event.preventDefault();
  dragDepth++;
  ui.composer.classList.toggle("is-dragging", !state.activeRun);
});
ui.composer.addEventListener("dragover", (event) => {
  if ([...event.dataTransfer.types].includes("Files")) {
    event.preventDefault();
    event.dataTransfer.dropEffect = state.activeRun ? "none" : "copy";
  }
});
ui.composer.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) ui.composer.classList.remove("is-dragging");
});
ui.composer.addEventListener("drop", (event) => {
  if (![...event.dataTransfer.types].includes("Files")) return;
  event.preventDefault();
  dragDepth = 0;
  ui.composer.classList.remove("is-dragging");
  if (!state.activeRun && event.dataTransfer.files.length > 1) {
    formError("Choose one package photo at a time.");
    return;
  }
  receiveFile(event.dataTransfer.files[0]);
});

void connect();
