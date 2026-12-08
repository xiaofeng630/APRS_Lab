"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const preview = $("rgb");
let state, panorama, selected = null, box = null, gesture = null;
let scale = 1, fitScale = 1, offsetX = 0, offsetY = 0, width = 0, height = 0;
let mode = "draw", space = false, busy = false, undo = [];
let previewVersion = 0, previewTimer, previewRunning = false, requestedPreview = null;
const displayStatus = { todo: "待完成", done: "已完成", skipped: "已跳过" };

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data)
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

function record() {
  return {
    status: state.status, floor: state.floor, room: state.room, scene_id: state.scene_id,
    targets: state.targets.map(({ id, category, description, bbox_xyxy, bbox_model, description_model, description_reviewed }) =>
      ({ id, category, description, bbox_xyxy, bbox_model, description_model, description_reviewed }))
  };
}

function sceneDraft() {
  return { floor: $("floor").value.trim(), room: $("room").value.trim(), scene_id: $("scene-id").value.trim() };
}

function explicitCategory(category) {
  return category === state.default_category ? "" : category ?? "";
}

function editorDirty() {
  const saved = state.targets.find((target) => target.id === selected);
  return explicitCategory($("category").value.trim()) !== explicitCategory(saved?.category) ||
    $("description").value.trim() !== (saved?.description ?? "") ||
    String(box) !== String(saved?.bbox_xyxy ?? null);
}

function sceneDirty() {
  return Object.entries(sceneDraft()).some(([key, value]) => state[key] !== value);
}

function updateControls() {
  if (!state) return;
  const index = state.images.findIndex(({ name }) => name === state.image);
  $("previous").disabled = busy || index === 0;
  $("next").disabled = busy || index === state.images.length - 1;
  $("images").disabled = busy;
  $("save").disabled = busy;
  $("review").disabled = busy;
  $("delete").disabled = busy || !selected;
  $("undo").disabled = busy || !undo.length;
  $("done").disabled = busy;
  $("skip").disabled = busy;
  for (const input of document.querySelectorAll("form input, form textarea, #scene-form button")) input.disabled = busy;
  $("done").textContent = state.status === "done" ? "已完成 · 下一张" : "完成此图";
  $("skip").textContent = state.status === "skipped" ? "恢复此图" : "跳过此图";
}

function renderState() {
  const done = state.images.filter(({ status }) => status === "done").length;
  const skipped = state.images.filter(({ status }) => status === "skipped").length;
  const eligible = state.images.reduce((sum, image) => sum + image.eligible, 0);
  const index = state.images.findIndex(({ name }) => name === state.image);
  $("progress").textContent = `第 ${index + 1} / ${state.images.length} 张 · 已完成 ${done} · 已跳过 ${skipped} · 有效目标 ${eligible}`;
  const options = state.images.map((image, i) => new Option(
    `${String(i + 1).padStart(2, "0")}  ${image.name} · ${displayStatus[image.status]}`, image.name));
  $("images").replaceChildren(...options);
  $("images").value = state.image;
  $("category-suggestions").replaceChildren(...state.category_suggestions.map((category) => new Option(category)));
  $("floor").value = state.floor;
  $("room").value = state.room;
  $("scene-id").value = state.scene_id;
  renderTargets();
}

function renderTargets() {
  const saved = state.targets.filter((target) => target.eligible && target.description).length;
  $("counts").textContent = `${state.targets.length} 个 · ${saved} 个有效`;
  const items = state.targets.map((target, index) => {
    const li = document.createElement("li"), button = document.createElement("button");
    const title = document.createElement("span"), ratio = document.createElement("span");
    title.textContent = `${index + 1}. ${explicitCategory(target.category) || target.description || "待补描述"}`;
    ratio.textContent = !target.description ? "待补描述" : target.description_model && !target.description_reviewed
      ? "待审核" : percent(target.visible_ratio_at_final);
    ratio.className = target.eligible && target.description && !ratio.textContent.startsWith("待") ? "good" : "warning";
    button.setAttribute("aria-current", String(target.id === selected));
    button.title = target.description;
    button.append(title, ratio);
    button.addEventListener("click", () => chooseTarget(target.id));
    li.append(button);
    return li;
  });
  $("targets").replaceChildren(...items);
  updateControls();
}

function loadEditor(id = null) {
  const target = state.targets.find((candidate) => candidate.id === id);
  selected = target?.id ?? null;
  box = target?.bbox_xyxy ?? null;
  $("editor-title").textContent = selected ? "编辑目标" : "新目标";
  $("category").value = explicitCategory(target?.category);
  $("description").value = target?.description ?? "";
  const needsReview = Boolean(target?.description_model && !target.description_reviewed);
  $("review").hidden = !needsReview;
  const descriptionStatus = !target ? "" : !target.description ? "待补描述" :
    target.description_model ? `${target.description_model} 生成 · ${needsReview ? "待审核" : "已审核"}` : "人工描述";
  $("description-status").textContent = target?.bbox_model ? `教师生成的框 · ${descriptionStatus}` : descriptionStatus;
  renderTargets();
  paint();
  queuePreview();
}

function chooseTarget(id = null) {
  if (!state || busy || selected === id && id !== null) return;
  if (editorDirty()) return message("请先保存当前目标，或按 Esc 放弃未保存的修改。", true);
  loadEditor(id);
  message("");
}

async function openState(next) {
  state = next;
  undo = [];
  panorama = null;
  renderState();
  loadEditor();
  const image = new Image();
  image.src = "/panorama?" + new URLSearchParams({ image: state.image });
  await image.decode();
  if (image.naturalWidth !== state.size[0] || image.naturalHeight !== state.size[1]) {
    throw new Error("全景图尺寸与标注规格不符");
  }
  panorama = image;
  fit(false);
}

async function perform(action) {
  if (!state || busy) return;
  busy = true;
  updateControls();
  try {
    await action();
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}

async function selectImage(name) {
  if (name && name !== state.image) {
    await openState(await api("/api/select", { image: name }));
    message("");
  }
}

function navigate(name) {
  if (!state || !name || name === state.image) return;
  $("images").value = state.image;
  if (editorDirty() || sceneDirty()) return message("请先保存修改，或按 Esc 放弃修改后再切换图片。", true);
  perform(() => selectImage(name));
}

function adjacent(step) {
  const index = state.images.findIndex(({ name }) => name === state.image);
  return state.images[index + step]?.name;
}

async function commit(draft, id, { remember = true, preserveEditor = false } = {}) {
  const before = record();
  state = await api("/api/save", { image: state.image, revision: state.revision, ...draft });
  if (remember) {
    undo.push(before);
    if (undo.length > 30) undo.shift();
  }
  renderState();
  if (preserveEditor) paint();
  else loadEditor(id);
}

function saveTarget(review = false) {
  if (!box) return message("请先在全景图上绘制目标框。", true);
  if (!$("target-form").reportValidity()) return;
  const id = selected ?? crypto.randomUUID().replaceAll("-", "");
  const previous = state.targets.find((entry) => entry.id === selected);
  const sameBox = previous && String(box) === String(previous.bbox_xyxy);
  const description = $("description").value.trim();
  const target = { id, bbox_xyxy: box, category: $("category").value, description };
  if (sameBox && previous.bbox_model) target.bbox_model = previous.bbox_model;
  if (previous?.description_model && description === previous.description) {
    if (!sameBox) target.description = "";
    else {
      target.description_model = previous.description_model;
      target.description_reviewed = review || previous.description_reviewed;
    }
  }
  const draft = record();
  draft.targets = selected ? draft.targets.map((entry) => entry.id === selected ? target : entry) : [...draft.targets, target];
  perform(async () => {
    const status = sameBox ? state.status : "todo";
    await commit({ ...draft, ...sceneDraft(), status }, id);
    const saved = state.targets.find((entry) => entry.id === id);
    message(!saved.description ? "目标框已保存，正式导出前需要补充描述。" :
      saved.eligible ? "目标已保存。" : "目标已保存。最终可见率不足 80%，导出时跳过该目标。");
  });
}

function changeStatus(status, goNext) {
  if (!state || busy) return;
  if (editorDirty()) return message("请先保存当前目标，再更改图片进度。", true);
  perform(async () => {
    if (state.status !== status || sceneDirty()) {
      await commit({ ...record(), ...sceneDraft(), status }, selected);
    }
    const next = adjacent(1);
    if (goNext && next) await selectImage(next);
    message(status === "todo" ? "已恢复此图。" : `上一操作 · ${displayStatus[status]}`);
  });
}

function deleteTarget() {
  if (busy || !selected) return;
  perform(async () => {
    const draft = record();
    draft.targets = draft.targets.filter((target) => target.id !== selected);
    await commit({ ...draft, ...sceneDraft(), status: "todo" }, null);
    message("目标已删除，可撤销。");
  });
}

function undoChange() {
  if (busy || !undo.length) return;
  if (editorDirty() || sceneDirty()) return message("请先保存修改，或按 Esc 放弃修改后再撤销。", true);
  perform(async () => {
    await commit(undo.at(-1), selected, { remember: false });
    undo.pop();
    message("已撤销。");
  });
}

function percent(ratio) {
  return (ratio * 100).toFixed(1) + "%";
}

function queuePreview() {
  const version = ++previewVersion;
  clearTimeout(previewTimer);
  requestedPreview = null;
  if (!box) {
    preview.hidden = true;
    $("preview-empty").hidden = false;
    $("preview-empty").textContent = "画框或选择目标查看预览";
    $("pt").textContent = "—";
    $("visibility").textContent = "—";
    $("visibility").className = "";
    return;
  }
  if (preview.hidden) $("preview-empty").textContent = "正在投影…";
  const request = { version, image: state.image, bbox_xyxy: box };
  previewTimer = setTimeout(() => {
    requestedPreview = request;
    renderPreview();
  }, 150);
}

async function renderPreview() {
  if (previewRunning || !requestedPreview) return;
  previewRunning = true;
  const { version, ...request } = requestedPreview;
  requestedPreview = null;
  try {
    const target = await api("/api/preview", request);
    if (version !== previewVersion) return;
    preview.src = "data:image/jpeg;base64," + target.jpeg;
    preview.hidden = false;
    $("preview-empty").hidden = true;
    $("pt").textContent = `PT ${target.center.yaw_deg.toFixed(2)}°, ${target.center.pitch_deg.toFixed(2)}°`;
    $("visibility").textContent = `可见 ${percent(target.visible_ratio_at_final)}${target.eligible ? "" : " · 低于 80%"}`;
    $("visibility").className = target.eligible ? "good" : "warning";
  } catch (error) {
    if (version === previewVersion) {
      preview.hidden = true;
      $("preview-empty").hidden = false;
      $("preview-empty").textContent = error.message;
      $("pt").textContent = $("visibility").textContent = "—";
    }
  } finally {
    previewRunning = false;
    renderPreview();
  }
}

function modulo(number, period) { return ((number % period) + period) % period; }
function clamp(number, low, high) { return Math.max(low, Math.min(high, number)); }

function fit(seam) {
  if (!panorama || !width || !height) return;
  const [w, h] = state.size;
  fitScale = Math.min(width / w, height / h);
  scale = fitScale;
  offsetX = seam ? width / 2 : (width - w * scale) / 2;
  offsetY = (height - h * scale) / 2;
  paint();
}

function resize() {
  const bounds = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const x = (width / 2 - offsetX) / scale, y = (height / 2 - offsetY) / scale;
  width = bounds.width;
  height = bounds.height;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (panorama) {
    fitScale = Math.min(width / state.size[0], height / state.size[1]);
    scale = Math.max(fitScale, scale);
    offsetX = width / 2 - x * scale;
    offsetY = height / 2 - y * scale;
    boundPan();
  }
  paint();
}

function boundPan() {
  const [w, h] = state.size;
  offsetX = modulo(offsetX, w * scale);
  const imageHeight = h * scale;
  offsetY = imageHeight < height ? (height - imageHeight) / 2 : clamp(offsetY, height - imageHeight, 0);
}

function paint() {
  ctx.fillStyle = "#111518";
  ctx.fillRect(0, 0, width, height);
  if (!panorama) return;
  const [w, h] = state.size, period = w * scale;
  const first = Math.floor(-offsetX / period);
  const last = Math.ceil((width - offsetX) / period);
  for (let i = first; i < last; i++) {
    ctx.drawImage(panorama, offsetX + i * period, offsetY, period, h * scale);
  }
  ctx.save();
  ctx.strokeStyle = "#f4e4a8";
  ctx.setLineDash([5, 5]);
  ctx.lineWidth = 1;
  for (let i = first; i <= last; i++) {
    const seam = offsetX + i * period;
    if (seam <= 1 || seam >= width - 1) continue;
    ctx.beginPath();
    ctx.moveTo(seam, offsetY);
    ctx.lineTo(seam, offsetY + h * scale);
    ctx.stroke();
  }
  ctx.restore();

  function rect(bbox, label, color, active) {
    const [x0, y0, x1, y1] = bbox;
    for (let i = first - 1; i <= last; i++) {
      const x = offsetX + (x0 + i * w) * scale, y = offsetY + y0 * scale;
      const boxWidth = (x1 - x0) * scale, boxHeight = (y1 - y0) * scale;
      if (x + boxWidth < 0 || x > width) continue;
      ctx.strokeStyle = "#101719";
      ctx.lineWidth = active ? 4 : 3;
      ctx.strokeRect(x, y, boxWidth, boxHeight);
      ctx.strokeStyle = color;
      ctx.lineWidth = active ? 2 : 1.5;
      ctx.strokeRect(x, y, boxWidth, boxHeight);
      if (label) {
        ctx.font = "12px system-ui";
        ctx.fillStyle = color;
        ctx.fillRect(x, y - 18, ctx.measureText(label).width + 10, 18);
        ctx.fillStyle = "#15211d";
        ctx.fillText(label, x + 5, y - 5);
      }
    }
  }

  for (const [index, target] of state.targets.entries()) {
    if (target.id !== selected) {
      const category = explicitCategory(target.category);
      rect(target.bbox_xyxy, category ? `${index + 1}. ${category}` : String(index + 1),
           target.eligible ? "#a4eacb" : "#ffd28a", false);
    }
  }
  if (box) {
    const index = state.targets.findIndex((target) => target.id === selected) + 1;
    const category = $("category").value.trim();
    rect(box, [index || "", category].filter(Boolean).join(" "), "#8beaff", true);
  }
  $("zoom").textContent = `${(100 * scale / fitScale).toFixed(0)}% 视图`;
}

function point(event) {
  const bounds = canvas.getBoundingClientRect();
  return [event.clientX - bounds.left, event.clientY - bounds.top];
}

function imagePoint(x, y) {
  return [(x - offsetX) / scale, clamp((y - offsetY) / scale, 0, state.size[1])];
}

function drawBox(start, end) {
  const w = state.size[0];
  const left = Math.floor(Math.min(start[0], end[0])), right = Math.ceil(Math.max(start[0], end[0]));
  const top = Math.floor(Math.min(start[1], end[1])), bottom = Math.ceil(Math.max(start[1], end[1]));
  if (right <= left || bottom <= top) return null;
  const x0 = modulo(left, w);
  return [x0, top, x0 + Math.min(right - left, w), bottom];
}

function modeChanged(next) {
  mode = next;
  $("draw-mode").setAttribute("aria-pressed", String(mode === "draw"));
  $("pan-mode").setAttribute("aria-pressed", String(mode === "pan"));
  canvas.classList.toggle("pan", mode === "pan" || space);
}

canvas.addEventListener("wheel", (event) => {
  if (!panorama || gesture) return;
  event.preventDefault();
  const [x, y] = point(event);
  const sensitivity = event.deltaMode === 1 ? .04 : .0015;
  const next = clamp(scale * Math.exp(-event.deltaY * sensitivity), fitScale, Math.max(3, fitScale * 6));
  offsetX = x - (x - offsetX) * next / scale;
  offsetY = y - (y - offsetY) * next / scale;
  scale = next;
  boundPan();
  paint();
}, { passive: false });

canvas.addEventListener("contextmenu", (event) => event.preventDefault());
canvas.addEventListener("pointerdown", (event) => {
  if (!panorama || busy || gesture || event.button > 2) return;
  event.preventDefault();
  canvas.focus();
  const [x, y] = point(event);
  const pan = mode === "pan" || space || event.button !== 0;
  if (!pan && (y < offsetY || y > offsetY + state.size[1] * scale)) return;
  gesture = { id: event.pointerId, pan, x, y, offsetX, offsetY, start: imagePoint(x, y), original: box, moved: false };
  canvas.setPointerCapture(event.pointerId);
  canvas.classList.toggle("panning", pan);
});

canvas.addEventListener("pointermove", (event) => {
  if (gesture?.id !== event.pointerId) return;
  const [x, y] = point(event);
  if (!gesture.moved && Math.hypot(x - gesture.x, y - gesture.y) < 2) return;
  gesture.moved = true;
  if (gesture.pan) {
    offsetX = gesture.offsetX + x - gesture.x;
    offsetY = gesture.offsetY + y - gesture.y;
    boundPan();
  } else {
    box = drawBox(gesture.start, imagePoint(x, y));
    queuePreview();
  }
  paint();
});

function endGesture(event, cancelled = false) {
  if (gesture?.id !== event.pointerId) return;
  const { pan, moved, original, start } = gesture;
  gesture = null;
  canvas.classList.remove("panning");
  if (pan) return;
  if (cancelled || moved && !box) {
    box = original;
    queuePreview();
    paint();
  } else if (moved) {
    queuePreview();
  } else {
    const target = [...state.targets].reverse().find(({ bbox_xyxy: [x0, y0, x1, y1] }) =>
      start[1] >= y0 && start[1] < y1 && modulo(start[0] - x0, state.size[0]) < x1 - x0);
    if (target) chooseTarget(target.id);
  }
}
canvas.addEventListener("pointerup", (event) => endGesture(event));
canvas.addEventListener("pointercancel", (event) => endGesture(event, true));
new ResizeObserver(resize).observe(canvas);

$("draw-mode").onclick = () => modeChanged("draw");
$("pan-mode").onclick = () => modeChanged("pan");
$("reset").onclick = () => fit(false);
$("seam").onclick = () => fit(true);
$("new").onclick = () => chooseTarget();
$("delete").onclick = deleteTarget;
$("undo").onclick = undoChange;
$("category").oninput = paint;
$("previous").onclick = () => navigate(adjacent(-1));
$("next").onclick = () => navigate(adjacent(1));
$("images").onchange = (event) => navigate(event.target.value);
$("done").onclick = () => changeStatus("done", true);
$("skip").onclick = () => changeStatus(state.status === "skipped" ? "todo" : "skipped", state.status !== "skipped");
$("target-form").onsubmit = (event) => { event.preventDefault(); saveTarget(); };
$("review").onclick = () => saveTarget(true);
$("scene-form").onsubmit = (event) => {
  event.preventDefault();
  perform(async () => {
    await commit({ ...record(), ...sceneDraft() }, selected, { preserveEditor: true });
    message("场景信息已保存。");
  });
};

window.addEventListener("beforeunload", (event) => {
  if (state && (editorDirty() || sceneDirty())) {
    event.preventDefault();
    event.returnValue = "";
  }
});
window.addEventListener("keydown", (event) => {
  if (!state) return;
  const key = event.key.toLowerCase();
  const writing = event.target.matches("input, textarea, select, [contenteditable]");
  if ((event.ctrlKey || event.metaKey) && key === "s") {
    event.preventDefault();
    if (!busy) {
      if (!editorDirty() && sceneDirty()) $("scene-form").requestSubmit();
      else saveTarget();
    }
  } else if (key === "escape" && !busy) {
    loadEditor(selected);
    renderState();
    message("已放弃未保存的修改。");
  } else if (!writing && (event.ctrlKey || event.metaKey) && key === "z") {
    event.preventDefault();
    undoChange();
  } else if (!writing && !event.ctrlKey && !event.metaKey && !event.altKey) {
    if (key === " " && (event.target === canvas || event.target === document.body)) {
      event.preventDefault();
      space = true;
      modeChanged(mode);
    } else if (key === "n") chooseTarget();
    else if (key === "f") fit(false);
    else if (key === "m") fit(true);
    else if (key === "[") navigate(adjacent(-1));
    else if (key === "]") navigate(adjacent(1));
    else if (key === "delete") deleteTarget();
  }
});
window.addEventListener("keyup", (event) => {
  if (event.key === " ") { space = false; modeChanged(mode); }
});
window.addEventListener("blur", () => { space = false; modeChanged(mode); });

busy = true;
api("/api/state").then(openState).catch((error) => message(error.message, true)).finally(() => {
  busy = false;
  updateControls();
});
