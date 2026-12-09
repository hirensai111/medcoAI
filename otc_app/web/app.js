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
  railNew: at("rail-new"),
  traceLink: at("trace-link"),
  traceToggle: at("trace-toggle"),
  traceBadge: at("trace-badge"),
  traceClose: at("trace-close"),
  traceScrim: at("trace-scrim"),
  shell: at("shell"),
  sidebarToggle: at("sidebar-toggle"),
  replayPicker: at("replay-picker"),
  replayControl: at("replay-control"),
  demoSection: at("demo-section"),
  demos: [...document.querySelectorAll("[data-demo]")],
  prompts: [...document.querySelectorAll("[data-prompt]")],
};

const DEFAULT_QUESTION = "What is this medicine, and has it been recalled?";
const DEMO_QUESTIONS = {"prescription-batch": "What's on this prescription, and what is each one for?"};
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const HEALTH_RETRY_MS = 15_000;
const CASE_LABELS = {
  "allegra-package": "Allegra · verified label",
  "wrong-strength": "Dolo 650 · wrong strength",
  "confirmed-recall-lot": "Systane · recalled lot",
  "recall-lot-unreadable": "Systane · lot missing",
  "generic-fallback": "Allegra · generic fallback",
  "no-label-match": "Saridon · no label match",
  "non-medicine": "Candy wrapper · non-medicine",
  "unreadable": "Unreadable photo",
  "prescription-batch": "Sample prescription · 3 medicines",
};
const TOOL_LABELS = {
  lookup_drug_label: "Look up drug label",
  check_recalls: "Check FDA recalls",
  lookup_prescription_labels: "Verify prescription (batch)",
};
const KIND_LABELS = {model: "Model", mcp: "MCP", tool: "Tool", agent: "Agent"};
const SOURCE_LABELS = {
  label: ["FDA label", "fda"],
  recall: ["FDA recall records", "fda"],
  photo: ["Your photo or prescription", "neutral"],
  general: ["General knowledge · not from FDA records", "general"],
};
const STEP_STATES = {
  working: ["Running", "neutral"],
  ok: ["Done", "success"],
  skipped: ["Skipped", "neutral"],
  rejected: ["Rejected", "error"],
  error: ["Error", "error"],
};
const TOOL_STATES = {
  working: ["Running", "neutral"],
  found: ["Found", "success"],
  empty: ["Empty", "neutral"],
  mismatch: ["Mismatch", "warning"],
  ambiguous: ["Inconclusive", "warning"],
  outside_scope: ["Outside scope", "warning"],
  partial: ["Partly found", "warning"],
  error: ["Error", "error"],
};
const ANSWER_STATES = {
  identified: ["Verified label", "success"],
  prescription: ["Prescription read", "success"],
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
  turns: [],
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
  if (reading.kind === "prescription") {
    card.append(element("p", "result-note",
      (reading.prescription_items || []).length + " medicine lines read. Patient and prescriber details are not requested or stored."));
  } else if (values.childElementCount) card.append(values);
  else {
    const message = reading.kind === "non_medicine"
      ? "The input was classified as a non-medicine image."
      : "No usable package details were transcribed.";
    card.append(element("p", "result-note", message));
  }
  parent.append(card);
}

const LOOKUP_STATES = {
  found: ["FDA label found", "success"],
  mismatch: ["Strength not found", "warning"],
  empty: ["Not in FDA records", "neutral"],
  ambiguous: ["Inconclusive", "warning"],
  error: ["Lookup error", "error"],
};

function renderPrescription(parent, prescription) {
  const card = element("section", "result-card prescription-card");
  card.append(element("h3", null, "Prescription · " + prescription.items.length + " medicines"));
  const list = element("ol", "rx-list");
  for (const item of prescription.items) {
    const lookup = item.lookup || {};
    const label = lookup.label || {};
    const row = element("li", "rx-item");
    const head = element("div", "rx-head");
    head.append(
      element("strong", null, [item.name, item.strength, item.dosage_form].filter(Boolean).join(" ")),
      pill(...(LOOKUP_STATES[lookup.status] || [lookup.status || "Unknown", "neutral"])),
    );
    row.append(head);
    if (item.directions) row.append(element("p", "rx-directions", "As written: " + item.directions));
    if (lookup.found) {
      row.append(details([
        ["FDA generic name", label.generic], ["Product type", label.product_type],
        ["Matched by", lookup.match_level === "ingredient_only" ? "Ingredient only (no strength written)" : "Ingredient and strength"],
        ["Matching products", lookup.matching_products], ["Example labeler", label.manufacturer],
      ]));
      sourceLink(row, label.source_url, "FDA label for " + item.name);
    } else if (lookup.message) {
      row.append(element("p", "result-note", lookup.message));
    }
    list.append(row);
  }
  card.append(list);
  if (prescription.lines_omitted) {
    card.append(element("p", "result-note", prescription.lines_omitted + " more medicine lines were not checked; ask about them separately."));
  }
  card.append(element("p", "result-note",
    "Labels are matched to the medicine, not the exact package your pharmacy dispensed. Only medicine lines are kept: "
    + "the app has no fields for patient or prescriber details and asks the model to skip them."));
  parent.append(card);
}

function isPdf(file) {
  return file?.type === "application/pdf" || /\.pdf$/i.test(file?.name || "");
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

  if (answer.answered_by === "model" && answer.sources?.length) {
    const basis = element("div", "answer-basis");
    basis.setAttribute("aria-label", "Where this answer comes from");
    for (const source of answer.sources) {
      const [label, tone] = SOURCE_LABELS[source] || [source, "neutral"];
      const chip = element("span", "basis-chip", label);
      chip.dataset.tone = tone;
      basis.append(chip);
    }
    run.reply.content.append(basis);
  }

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
  if (answer.prescription) {
    renderPrescription(body, answer.prescription);
    // Show the per-medicine results right away on the turn that read the prescription.
    evidence.open = Boolean(run.reading);
    evidence.querySelector("summary").textContent = "View the prescription and FDA labels";
  }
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
  if (run.turn) finishTraceTurn(run.turn, answer.status === "error" ? "Lookup error" : null);
  if (atBottom) scrollChatToBottom();
}

function traceBlock(title, value) {
  const block = element("section", "trace-block");
  block.append(element("h4", null, title), element("pre", null, JSON.stringify(value, null, 2)));
  return block;
}

function duration(ms) {
  return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + " s";
}

function stepLabel(data) {
  return data.kind === "tool" ? TOOL_LABELS[data.tool] || data.tool : data.label || data.step;
}

function stepSource(data) {
  if (data.kind === "tool") return "MCP tool · " + data.tool;
  if (data.provider) return KIND_LABELS[data.kind] + " · " + data.provider;
  return (KIND_LABELS[data.kind] || data.kind) + " · " + data.step;
}

function startTraceTurn(question, reply) {
  for (const turn of state.turns) turn.group.open = false;
  const index = state.turns.length + 1;
  const group = element("details", "trace-turn");
  group.open = true;
  const summary = element("summary");
  const title = element("span", "trace-turn-title");
  title.append(element("span", "trace-turn-index", "Q" + index), element("span", "trace-turn-question", question));
  const meta = element("span", "trace-turn-meta", "Running…");
  summary.append(title, meta);
  const list = element("ol", "trace-steps");
  group.append(summary, list);
  ui.traceList.append(group);
  ui.traceEmpty.hidden = true;
  const turn = {index, group, list, meta, reply, rows: new Map(), tools: 0, models: 0, started: performance.now()};
  state.turns.push(turn);
  updateTraceCounts(turn);
  return turn;
}

function renderStep(turn, data, finished) {
  const isTool = data.kind === "tool";
  let row = turn.rows.get(data.id);
  if (!row) {
    const item = element("li", "trace-item");
    item.dataset.kind = data.kind;
    const disclosure = element("details");
    const summary = element("summary");
    const kind = element("span", "trace-kind", KIND_LABELS[data.kind] || data.kind);
    kind.dataset.kind = data.kind;
    const name = element("span", "trace-name");
    name.append(element("span", "trace-step", String(data.id).padStart(2, "0")), element("span", "trace-tool", stepLabel(data)));
    const status = element("span", "trace-status pill");
    const time = element("span", "trace-time");
    summary.append(kind, name, time, status);
    const body = element("div", "trace-body");
    body.append(element("code", "trace-id", stepSource(data)));
    if (data.inputs?.reason) body.append(element("p", "trace-reason", data.inputs.reason));
    body.append(traceBlock("Inputs", data.inputs));
    disclosure.append(summary, body);
    item.append(disclosure);
    turn.list.append(item);

    const chip = element("li", "step-chip");
    chip.dataset.kind = data.kind;
    const chipTime = element("span", "step-time");
    chip.append(element("span", "step-dot"), element("span", "step-kind", KIND_LABELS[data.kind] || data.kind),
      element("span", "step-label", stepLabel(data)), chipTime);
    turn.reply.stepList.append(chip);

    row = {item, body, status, time, chip, chipTime};
    turn.rows.set(data.id, row);
    if (isTool) turn.tools += 1;
    if (data.kind === "model") turn.models += 1;
  }
  const outcome = finished ? (isTool ? data.result.status : data.status) : "working";
  const [label, tone] = (isTool ? TOOL_STATES : STEP_STATES)[outcome] || ["Complete", "neutral"];
  row.status.textContent = label;
  row.status.dataset.tone = tone;
  row.item.dataset.status = outcome;
  row.chip.dataset.status = outcome;
  row.chip.dataset.tone = tone;
  if (finished) {
    row.time.textContent = duration(data.elapsed_ms);
    row.chipTime.textContent = duration(data.elapsed_ms);
    const failed = outcome === "error" || outcome === "rejected";
    row.body.append(traceBlock(failed ? "Error" : isTool ? "Result" : "Output", isTool ? data.result : data.output));
  } else {
    turn.reply.stepSummary.textContent = stepLabel(data) + "…";
  }
  updateTraceCounts(turn);
}

function finishTraceTurn(turn, problem = null) {
  if (turn.finished) return;
  turn.finished = true;
  const total = performance.now() - turn.started;
  const steps = turn.rows.size;
  const parts = [steps + (steps === 1 ? " step" : " steps"), turn.tools + (turn.tools === 1 ? " tool call" : " tool calls"), duration(total)];
  turn.meta.textContent = (problem ? problem + " · " : "") + parts.join(" · ");
  turn.group.dataset.status = problem ? "problem" : "complete";
  turn.reply.stepSummary.textContent = (problem ? problem + " · " : "") + parts.join(" · ");
  turn.reply.steps.open = false;
  turn.reply.steps.dataset.state = "done";
}

function markPendingTrace(turn, label, tone) {
  if (!turn) return;
  for (const row of turn.rows.values()) {
    if (row.item.dataset.status !== "working") continue;
    row.status.textContent = label;
    row.status.dataset.tone = tone;
    row.item.dataset.status = label.toLowerCase();
    row.chip.dataset.status = label.toLowerCase();
    row.chip.dataset.tone = tone;
  }
  finishTraceTurn(turn, label);
}

function updateTraceCounts(turn) {
  const count = turn ? turn.rows.size : 0;
  ui.traceCount.textContent = String(count);
  ui.traceBadge.textContent = String(count);
  ui.traceBadge.hidden = !count;
}

function inspectTurn(turn) {
  setTraceOpen(true);
  for (const other of state.turns) other.group.open = other === turn;
  turn.group.scrollIntoView({block: "start", behavior: "smooth"});
}

function setRunStatus(message, tone = "neutral") {
  ui.runStatus.textContent = message;
  ui.runStatus.dataset.tone = tone;
}

function formError(message = "") {
  ui.formError.textContent = message;
  ui.formError.hidden = !message;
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
  const content = element("div", "chat-reply");
  const message = element("p", "chat-text", "Thinking…");
  const steps = element("details", "chat-steps");
  steps.open = true;
  steps.dataset.state = "working";
  const stepSummary = element("span", "chat-steps-summary", "Starting…");
  const summary = element("summary");
  summary.append(stepSummary);
  const stepList = element("ol", "chat-steps-list");
  const inspect = element("button", "inspect-button", "Inspect in trace");
  inspect.type = "button";
  steps.append(summary, stepList, inspect);
  content.append(element("p", "chat-speaker", "MedCoAI"), steps, message);
  assistantTurn.append(avatar, content);
  ui.transcript.append(userTurn, assistantTurn);
  scrollChatToBottom();
  return {turn: assistantTurn, userContent, content, message, steps, stepSummary, stepList, inspect};
}

function showSentPhoto(reply, file) {
  const attachment = element("div", "chat-sent-photo");
  if (isPdf(file)) {
    attachment.append(element("span", "chat-file-badge", "PDF"));
  } else {
    const preview = element("img", "chat-image");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = URL.createObjectURL(file);
    state.chatImages.add(preview.src);
    attachment.append(preview);
  }
  attachment.append(element("span", "chat-file-name", file.name));
  reply.userContent.prepend(attachment);
  scrollChatToBottom();
}

function canChat() {
  return state.health?.mode === "replay" || state.health?.vision_configured === true;
}

function updateControls() {
  const busy = Boolean(state.activeRun);
  ui.send.disabled = !canChat() || busy || !ui.question.value.trim()
    || (state.health?.mode === "replay" && state.file && !ui.replayPicker.value);
  ui.send.hidden = busy;
  ui.stop.hidden = !busy;
  ui.fileButton.disabled = busy;
  ui.fileInput.disabled = busy;
  ui.removeFile.disabled = busy;
  ui.replayControl.hidden = state.health?.mode !== "replay" || !state.file;
  ui.replayPicker.disabled = busy;
  ui.question.placeholder = state.conversationId ? "Ask a follow-up…" : "Ask about a medicine, or add a package photo or prescription…";
  ui.composer.setAttribute("aria-busy", String(busy));
  for (const button of ui.demos) button.disabled = busy || !state.health;
  for (const button of ui.prompts) button.disabled = busy;
}

function attachFile(file, inheritedCase = "") {
  if (file && (!file.size || file.size > MAX_IMAGE_BYTES)) {
    throw new Error("Choose a photo or PDF up to 8 MB.");
  }
  if (file && !(file.type
    ? /^(?:image\/(?:jpeg|png|webp)|application\/pdf)$/.test(file.type)
    : /\.(?:jpe?g|png|webp|pdf)$/i.test(file.name))) {
    throw new Error("Choose a JPEG, PNG, or WebP photo, or a PDF.");
  }
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.file = file;
  state.previewUrl = file && !isPdf(file) ? URL.createObjectURL(file) : null;
  ui.attachment.hidden = !file;
  ui.attachment.dataset.kind = isPdf(file) ? "pdf" : "image";
  if (state.previewUrl) ui.attachmentImage.src = state.previewUrl;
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
  state.turns = [];
  ui.traceList.replaceChildren();
  updateTraceCounts(null);
  ui.traceEmpty.hidden = false;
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
  } else if (type === "tool_start" || type === "tool_result" || type === "step_start" || type === "step_result") {
    const finished = type.endsWith("_result");
    const data = type.startsWith("tool_") ? {kind: "tool", ...payload} : payload;
    renderStep(run.turn, data, finished);
    if (!finished) setRunStatus(stepLabel(data));
  } else if (type === "answer") {
    renderAnswer(run, payload);
  }
}

async function sendMessage(demoCase = "") {
  if (state.activeRun || !state.health) return;
  const replay = state.health.mode === "replay";
  const selectedCase = demoCase || ui.replayPicker.value;
  const question = demoCase ? DEMO_QUESTIONS[demoCase] || DEFAULT_QUESTION : ui.question.value.trim();
  if (!question || (replay && (demoCase || state.file) && !selectedCase)) return;
  if (!replay && !state.health.vision_configured) return;

  const controller = new AbortController();
  const {signal} = controller;
  ui.workspace.dataset.state = "working";
  ui.hero.hidden = true;
  ui.analysis.hidden = false;
  const reply = appendReply(question);
  const run = {controller, reading: null, reply, turn: startTraceTurn(question, reply)};
  reply.inspect.addEventListener("click", () => inspectTurn(run.turn));
  state.activeRun = run;
  formError();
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
      markPendingTrace(run.turn, "Stopped", "neutral");
      ui.workspace.dataset.state = "complete";
      run.reply.turn.dataset.status = "stopped";
      run.reply.message.textContent = "Response stopped. You can send the question again when you're ready.";
      setRunStatus("Response stopped");
    } else {
      markPendingTrace(run.turn, "Interrupted", "error");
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

let healthCheckInProgress = false;
let healthRetryTimer;

async function connect() {
  if (healthCheckInProgress || document.hidden) return;
  window.clearTimeout(healthRetryTimer);
  healthCheckInProgress = true;
  try {
    const response = await fetch("/health", {cache: "no-store", signal: AbortSignal.timeout(10_000)});
    if (!response.ok) throw new Error("The backend did not respond.");
    state.health = await response.json();
    const replay = state.health.mode === "replay";
    const available = canChat();
    ui.modeLabel.textContent = replay ? "Replay mode" : available ? "Live vision" : "Live vision unavailable";
    ui.modeDot.dataset.mode = available ? state.health.mode : "unavailable";
    ui.modeNote.textContent = replay
      ? "Replay uses saved records. Choose a replay case when attaching a photo."
      : available
        ? "Gemini processes medicine photos and questions."
        : "Live vision is not configured on the server yet. Checking again shortly.";
    ui.demoSection.hidden = !replay;
    const cases = new Set(state.health.replay_cases);
    const selectedCase = ui.replayPicker.value;
    ui.replayPicker.replaceChildren(new Option("Choose a replay case", ""));
    for (const id of cases) ui.replayPicker.add(new Option(CASE_LABELS[id] || id, id));
    if (cases.has(selectedCase)) ui.replayPicker.value = selectedCase;
    for (const button of ui.demos) button.hidden = !cases.has(button.dataset.demo);
  } catch {
    state.health = null;
    ui.modeLabel.textContent = "Disconnected";
    ui.modeDot.dataset.mode = "unavailable";
    ui.modeNote.textContent = "Trying to reconnect to MedCoAI…";
  } finally {
    healthCheckInProgress = false;
    updateControls();
    if (!canChat() && !document.hidden) healthRetryTimer = window.setTimeout(connect, HEALTH_RETRY_MS);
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

// Wide screens pin the trace beside the chat; narrower ones open it as a drawer.
const pinnedTrace = window.matchMedia("(min-width: 1200px)");
let traceOpener = null;

function storedTracePreference() {
  try {
    return localStorage.getItem("medcoai.trace");
  } catch {
    return null;
  }
}

function setTraceOpen(open, {remember = true} = {}) {
  const wasOpen = ui.tracePanel.dataset.open === "true";
  const drawer = !pinnedTrace.matches;
  ui.shell.dataset.trace = open ? "open" : "closed";
  ui.tracePanel.dataset.open = String(open);
  ui.tracePanel.inert = !open;
  ui.traceScrim.hidden = !open || !drawer;
  ui.traceToggle.setAttribute("aria-expanded", String(open));
  const label = open ? "Hide tool trace" : "Show tool trace";
  ui.traceToggle.setAttribute("aria-label", label);
  ui.traceToggle.title = label;
  if (remember && !drawer) {
    try {
      localStorage.setItem("medcoai.trace", open ? "open" : "closed");
    } catch {
      // Storage can be unavailable in private windows.
    }
  }
  if (!drawer || open === wasOpen) return;
  if (open) {
    traceOpener = document.activeElement;
    ui.tracePanel.focus({preventScroll: true});
  } else if (traceOpener && document.contains(traceOpener)) {
    traceOpener.focus({preventScroll: true});
  }
}

function toggleTrace(event) {
  event.preventDefault();
  setTraceOpen(ui.tracePanel.dataset.open !== "true");
}

function defaultTraceState() {
  setTraceOpen(pinnedTrace.matches && storedTracePreference() !== "closed", {remember: false});
}
pinnedTrace.addEventListener("change", defaultTraceState);
defaultTraceState();

function setSidebar(collapsed) {
  ui.shell.dataset.sidebar = collapsed ? "collapsed" : "expanded";
  ui.sidebarToggle.setAttribute("aria-expanded", String(!collapsed));
  const label = collapsed ? "Expand sidebar" : "Collapse sidebar";
  ui.sidebarToggle.setAttribute("aria-label", label);
  ui.sidebarToggle.title = label;
  try {
    localStorage.setItem("medcoai.sidebar", collapsed ? "collapsed" : "expanded");
  } catch {
    // Storage can be unavailable in private windows; the toggle still works.
  }
}

ui.newAnalysis.addEventListener("click", startNewChat);
ui.railNew.addEventListener("click", startNewChat);
ui.traceLink.addEventListener("click", toggleTrace);
ui.traceToggle.addEventListener("click", toggleTrace);
ui.traceClose.addEventListener("click", () => setTraceOpen(false));
ui.traceScrim.addEventListener("click", () => setTraceOpen(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && ui.tracePanel.dataset.open === "true" && !pinnedTrace.matches) setTraceOpen(false);
});
ui.sidebarToggle.addEventListener("click", () => setSidebar(ui.shell.dataset.sidebar !== "collapsed"));
try {
  if (localStorage.getItem("medcoai.sidebar") === "collapsed") setSidebar(true);
} catch {
  // Ignore unavailable storage.
}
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

document.addEventListener("visibilitychange", connect);
window.addEventListener("online", connect);
window.addEventListener("pageshow", (event) => {
  if (event.persisted) void connect();
});
updateControls();
void connect();
