const at = (id) => document.getElementById(id);

const ui = {
  workspace: at("workspace"),
  hero: at("hero"),
  analysis: at("analysis"),
  reading: at("reading"),
  answer: at("answer"),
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
  file: null,
  previewUrl: null,
  activeRun: null,
  reading: null,
  trace: new Map(),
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

const ingredientText = (items = []) => items.map(({name, strength}) =>
  [name, strength].filter(Boolean).join(" ")).filter(Boolean).join(", ");

function renderReading(reading) {
  state.reading = reading;
  const values = details([
    ["Brand", reading.brand], ["Generic name", reading.generic],
    ["Strength", reading.strength], ["Manufacturer / labeler", reading.manufacturer],
    ["Package NDC", reading.package_ndc], ["Package size", reading.package_size],
    ["Lot", reading.lot], ["Printed ingredients", ingredientText(reading.ingredients)],
  ]);
  ui.reading.replaceChildren(element("h2", null, reading.data_mode === "replay" ? "Replay transcription" : "Photo transcription"));
  if (values.childElementCount) ui.reading.append(values);
  else {
    const message = reading.kind === "non_medicine"
      ? "The input was classified as a non-medicine image."
      : "No usable package details were transcribed.";
    ui.reading.append(element("p", "result-note", message));
  }
  if (reading.data_mode === "replay") {
    ui.reading.append(element("p", "result-note", "Saved transcription for the selected demo case."));
  }
}

function productDetails(product, strength) {
  return details([
    ["Product", product.brand], ["Ingredient", product.generic],
    ["Strength", strength || ingredientText(product.active_ingredients)],
    ["Manufacturer / labeler", product.manufacturer], ["Package NDC", product.package_ndc],
  ]);
}

function renderCandidates(parent, candidates, status) {
  if (!candidates?.length) return;
  if (status === "mismatch" && state.reading) {
    const comparison = element("div", "compare-grid");
    const photographed = element("section", "result-card");
    photographed.append(
      element("h4", null, state.reading.data_mode === "replay" ? "Demo transcription" : "Uploaded package"),
      productDetails(state.reading, state.reading.strength),
    );
    const candidate = element("section", "result-card");
    candidate.append(element("h4", null, "Candidate label"), productDetails(candidates[0]));
    comparison.append(photographed, candidate);
    parent.append(comparison);
  }
  const remaining = status === "mismatch" && state.reading ? candidates.slice(1) : candidates;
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

function renderAnswer(answer) {
  let [title, tone] = ANSWER_STATES[answer.status] || ["Analysis complete", "neutral"];
  if (answer.recall_check?.recalls?.some((record) => record.package_match && record.lot_match === "match")) {
    [title, tone] = ["Recalled lot matched", "warning"];
  }
  const card = element("section", "result-card");
  card.append(pill(title, tone), element("p", "result-message", answer.message));
  if (state.reading?.data_mode === "replay") {
    card.append(element("p", "result-note", "Replay demonstration using saved records and scripted responses."));
  }
  if (answer.label) {
    const label = answer.label;
    card.append(productDetails(label));
    sectionText(card, "Purpose", label.purpose);
    if (label.warnings?.length) {
      const warnings = element("details", "result-disclosure");
      warnings.append(element("summary", null, "Label warnings"));
      sectionText(warnings, "Warnings from the label", label.warnings);
      card.append(warnings);
    }
    sourceLink(card, label.source_url, "View official drug label");
  }
  renderCandidates(card, answer.candidates, answer.status);
  renderRecall(card, answer.recall_check);
  ui.answer.replaceChildren(card);
  ui.workspace.dataset.state = answer.status === "error" ? "error" : "complete";
  setRunStatus(title, tone);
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

function updateControls() {
  const busy = Boolean(state.activeRun);
  const available = state.health?.mode === "replay" || state.health?.vision_configured;
  ui.send.disabled = !available || busy || !state.file || !ui.question.value.trim()
    || (state.health?.mode === "replay" && !ui.replayPicker.value);
  ui.send.hidden = busy;
  ui.stop.hidden = !busy;
  ui.fileButton.disabled = busy;
  ui.fileInput.disabled = busy;
  ui.removeFile.disabled = busy;
  ui.replayControl.hidden = state.health?.mode !== "replay" || !state.file;
  ui.replayPicker.disabled = busy;
  ui.question.readOnly = busy;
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
    resetAnalysisView();
  } catch (error) {
    formError(error.message);
  }
}

function clearResults() {
  state.reading = null;
  state.trace.clear();
  ui.reading.replaceChildren();
  ui.answer.replaceChildren();
  ui.traceList.replaceChildren();
  ui.traceCount.textContent = "0";
  ui.traceEmpty.hidden = false;
}

function resetAnalysisView() {
  clearResults();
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

function receiveEvent(type, payload) {
  if (type === "reading") {
    renderReading(payload);
    setRunStatus("Transcription ready");
  } else if (type === "tool_start" || type === "tool_result") {
    const finished = type === "tool_result";
    renderTrace(payload, finished);
    if (!finished) setRunStatus(TOOL_LABELS[payload.tool] || payload.tool);
  } else if (type === "answer") {
    renderAnswer(payload);
  }
}

async function runAnalysis(demoCase = "") {
  if (state.activeRun || !state.health) return;
  const replay = state.health.mode === "replay";
  const selectedCase = demoCase || ui.replayPicker.value;
  const question = demoCase ? DEFAULT_QUESTION : ui.question.value.trim();
  if (!question || (!demoCase && !state.file) || (replay && !selectedCase)) return;
  if (!replay && !state.health.vision_configured) return;

  const run = new AbortController();
  state.activeRun = run;
  formError();
  clearResults();
  ui.question.value = question;
  ui.workspace.dataset.state = "working";
  ui.hero.hidden = true;
  ui.analysis.hidden = false;
  setRunStatus(demoCase ? "Loading demo" : "Reading package");
  updateControls();

  try {
    if (demoCase) {
      const image = await fetch("/demo-images/" + encodeURIComponent(demoCase), {signal: run.signal});
      if (!image.ok) throw new Error("The selected demo image is unavailable. Please try again.");
      const blob = await image.blob();
      if (run.signal.aborted) return;
      const extension = blob.type === "image/jpeg" ? "jpg" : blob.type === "image/webp" ? "webp" : "png";
      attachFile(new File([blob], demoCase + "." + extension, {type: blob.type}), demoCase);
      setRunStatus("Loading saved transcription");
    }
    const form = new FormData();
    form.set("image", state.file);
    form.set("question", question);
    if (replay) form.set("replay_case", selectedCase);
    const response = await fetch("/analyze", {method: "POST", body: form, signal: run.signal});
    await readEvents(response, (type, payload) => {
      if (state.activeRun === run && !run.signal.aborted) receiveEvent(type, payload);
    });
  } catch (error) {
    if (state.activeRun !== run) return;
    if (run.signal.aborted) {
      markPendingTrace("Stopped", "neutral");
      ui.workspace.dataset.state = "idle";
      setRunStatus("Analysis stopped");
    } else {
      markPendingTrace("Interrupted", "error");
      ui.workspace.dataset.state = "error";
      setRunStatus("Analysis interrupted", "error");
      formError(error.message || "The request could not be completed.");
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
      ? "Demos use saved transcriptions. Choose a replay case to run an uploaded photo."
      : available
        ? "Uploaded photos and questions are processed by Gemini."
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
ui.removeFile.addEventListener("click", () => {
  attachFile(null);
  resetAnalysisView();
});
ui.question.addEventListener("input", updateControls);
ui.replayPicker.addEventListener("change", () => {
  resetAnalysisView();
  updateControls();
});
ui.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  void runAnalysis();
});
ui.stop.addEventListener("click", () => state.activeRun?.abort());
ui.newAnalysis.addEventListener("click", () => {
  state.activeRun?.abort();
  state.activeRun = null;
  resetAnalysisView();
  attachFile(null);
  ui.question.value = "";
  updateControls();
  ui.question.focus();
});
ui.traceLink.addEventListener("click", (event) => {
  event.preventDefault();
  ui.tracePanel.scrollIntoView({block: "start"});
  ui.tracePanel.focus({preventScroll: true});
});
ui.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !ui.send.disabled) {
    event.preventDefault();
    ui.composer.requestSubmit();
  }
});
for (const button of ui.demos) {
  button.addEventListener("click", () => void runAnalysis(button.dataset.demo));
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
