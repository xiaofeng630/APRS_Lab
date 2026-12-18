"use strict";

const $ = (id) => document.getElementById(id);
const labels = {
  "": "全部", pending: "待标注", draft: "草稿", ready: "STOP 已通过", completed: "已完成",
  failed: "STOP 未通过", skipped: "已跳过",
};
const buttons = ["open", "prev-page", "next-page", "next", "export", "undo", "restart",
  "skip", "edit", "stop", "save", "assistance", "latest"];
let state;
let busy = false;
let reviewing = false;
let imagesReady = false;
let preview;
let previewPoint;
let previewTimer;
let previewRequest;
let immersive;
const immersiveRoute = /^\/vr\/?$/.test(location.pathname);
const movementButtons = [...document.querySelectorAll("[data-turn], [data-nudge]")];
const previewHint = $("candidate").textContent;

const signed = (angle) => angle > 0 ? `+${angle}°` : `${angle}°`;
const angles = (pose) => `Yaw ${pose.yaw_deg.toFixed(2)}° · Pitch ${pose.pitch_deg.toFixed(2)}°`;

function actionText(action) {
  if (!action) return "";
  if (action.action === "stop") return " → STOP";
  return ` → Yaw ${signed(action.delta_theta)} · Pitch ${signed(action.delta_phi)}`;
}

function options(select, entries, selected) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value, false, value === selected)));
}

function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

function controls() {
  const active = state?.active;
  const status = active?.status;
  const closed = status === "skipped" || status === "completed";
  const browsing = immersiveRoute && active?.free_browse;
  const pending = state?.filters.page ?? 0;
  for (const id of buttons) $(id).disabled = busy;
  $("open").disabled ||= !$("task-list").value;
  $("prev-page").disabled ||= pending === 0;
  $("next-page").disabled ||= (pending + 1) * 50 >= (state?.match_count ?? 0);
  $("stop").disabled ||= status !== "draft" || reviewing || !imagesReady || browsing;
  $("undo").disabled ||= !active || closed || (status === "draft" && active.steps === 0);
  $("restart").disabled ||= !active || closed;
  $("skip").disabled ||= !active || closed;
  $("edit").disabled ||= !closed && status !== "failed";
  $("save").disabled ||= browsing || (status !== "ready" && status !== "failed");
  $("latest").disabled ||= !reviewing;
  $("timeline").disabled = busy || browsing;
  const movementDisabled = busy || !imagesReady || reviewing || browsing || status !== "draft";
  $("egosphere").setAttribute("aria-disabled", String(movementDisabled));
  $("search-intent").disabled = movementDisabled;
  for (const button of movementButtons) {
    const tilt = {up: 1, down: -1}[button.dataset.nudge] ?? 0;
    const pitch = active?.pose.pitch_deg + tilt * state?.action_step_deg;
    button.disabled = movementDisabled || Math.abs(pitch) > 90;
  }
  immersive?.setControls(busy, reviewing);
}

function loadImage(kind, step) {
  const img = $(kind);
  const query = new URLSearchParams({rev: state.revision});
  if (step !== undefined) query.set("step", step);
  img.src = `/view/${kind}?${query}`;
  return img.decode();
}

async function showFrame(index) {
  const active = state.active;
  reviewing = index !== active.steps;
  imagesReady = false;
  $("pose").textContent = reviewing
    ? `${angles(active.timeline[index].pose)}（回看第 ${index + 1} 次观测）` : angles(active.pose);
  $("timeline").value = String(index);
  clearPreview();
  controls();
  await Promise.all([loadImage("rgb", index), loadImage("egosphere", index)]);
  immersive?.setFrame(index);
  imagesReady = true;
}

async function render(next) {
  const selectedTask = $("task-list").value;
  if (next.active?.id !== state?.active?.id) $("search-intent").value = "";
  state = next;
  const {active, filters, progress} = state;
  $("progress").textContent =
    `步长 ${state.action_step_deg}° · 完成 ${progress.completed ?? 0} / ${state.total} · 草稿 ${(progress.draft ?? 0) + (progress.ready ?? 0)}`
    + ` · 失败 ${progress.failed ?? 0} · 跳过 ${progress.skipped ?? 0}`;
  options($("category"), [["", "全部"], ...state.categories.map((name) => [name, name])], filters.category);
  $("scene").value = filters.scene;
  options($("status"), Object.entries(labels), filters.status);
  options($("task-list"), state.tasks.map((task) =>
    [task.id, `${task.id} · ${task.category} · ${labels[task.status]} · ${task.scene}`]), selectedTask);
  $("page").textContent = `${state.match_count} 条 · 第 ${filters.page + 1} 页`;
  $("active").hidden = !active;
  message(state.notice);
  if (!active) return;

  $("instruction").textContent = active.description;
  $("instruction-zh").textContent = active.description_zh || "暂无中文译文";
  $("task").textContent = `${active.id} · ${active.category} · ${labels[active.status]}`;
  $("steps").textContent = active.steps;
  $("stop-result").hidden = !active.stop;
  $("stop-value").textContent = active.stop
    ? `${(active.stop.visible_fraction * 100).toFixed(2)}% · ${active.stop.passed ? "通过" : "未通过"}（需 ≥80%）` : "";
  const showAssistance = !immersiveRoute && active.assistance;
  $("mode").textContent = immersiveRoute
    ? active.free_browse ? "自由浏览 · assisted" : active.assisted ? "正式标注 · 曾使用辅助" : "正式标注"
    : showAssistance ? "辅助标注" : active.assisted ? "第一人称 · 曾使用辅助" : "第一人称";
  $("assistance").textContent = active.assistance ? "返回第一人称" : "进入辅助标注";
  options($("timeline"), active.timeline.map((frame, i) =>
    [String(i), `${i + 1} · ${angles(frame.pose)}${actionText(frame.action)}`
      + (frame.search_intent ? ` · ${frame.search_intent}` : "")]), String(active.steps));

  immersive?.setState(active, state.camera, state.revision);
  $("aids").hidden = !showAssistance;
  if (!showAssistance) {
    $("panorama").removeAttribute("src");
    $("target_view").removeAttribute("src");
  }
  await Promise.all([showFrame(active.steps), ...(showAssistance
    ? [loadImage("panorama"), loadImage("target_view")] : [])]);
}

function sendOperation(operation, params, signal) {
  return fetch("/api/operation", {
    method: "POST", headers: {"Content-Type": "application/json"}, signal,
    body: JSON.stringify({revision: state.revision, operation, ...(immersiveRoute ? {surface: "vr"} : {}), ...params}),
  });
}

async function request(operation, params = {}) {
  if (busy) return;
  busy = true;
  clearPreview();
  controls();
  try {
    const response = operation ? await sendOperation(operation, params) : await fetch("/api/state");
    const result = await response.json();
    if (!response.ok) {
      if (response.status === 409 || response.status >= 500) {
        await render(await (await fetch("/api/state")).json());
      }
      throw new Error(result.error);
    }
    if (operation === "stop" || (operation === "move" && result.active.steps > state.active.steps)) {
      $("search-intent").value = "";
    }
    await render(result);
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = false;
    controls();
  }
}

function drawNavigation() {
  const active = state?.active;
  if (!active) return;
  const selected = Number($("timeline").value);
  const view = immersive?.freeReady ? immersive.freeSphere.pose : active.timeline[selected].pose;
  const yaw = view.yaw_deg;
  drawCompass($("compass"), yaw);
  drawEgoNavigation($("ego-navigation"), yaw, active.timeline[0].pose.yaw_deg, preview?.outline);
  $("compass-heading").textContent = `绝对 Yaw ${yaw.toFixed(2)}° · F 前 / B 后 / L 左 / R 右`;
  $("candidate").textContent = preview
    ? `候选 ${angles(preview.pose)} · 相对旋转 Yaw ${signed(preview.action.delta_theta)}`
      + ` / Pitch ${signed(preview.action.delta_phi)}`
    : previewHint;
}

function clearPreview() {
  clearTimeout(previewTimer);
  previewTimer = undefined;
  previewPoint = undefined;
  previewRequest?.abort();
  preview = undefined;
  drawNavigation();
}

function mayMove() {
  return $("egosphere").getAttribute("aria-disabled") === "false";
}

function queuePreview(point) {
  if (!mayMove()) return;
  previewPoint = point;
  if (!previewTimer && !previewRequest) previewTimer = setTimeout(showPreview, 35);
}

async function showPreview() {
  previewTimer = undefined;
  const point = previewPoint;
  previewPoint = undefined;
  const controller = new AbortController();
  previewRequest = controller;
  try {
    const response = await sendOperation("preview", point, controller.signal);
    if (response.ok) {
      const value = await response.json();
      if (!controller.signal.aborted && mayMove()) {
        preview = value;
        drawNavigation();
      }
    }
  } catch (error) {
    if (error.name !== "AbortError") console.debug("预览暂不可用", error);
  } finally {
    previewRequest = undefined;
    if (previewPoint && mayMove()) previewTimer = setTimeout(showPreview, 35);
  }
}

function egoPoint(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  const clamp = (value) => Math.max(0, Math.min(1, value));
  return {u: clamp((event.clientX - rect.left) / rect.width),
    v: clamp((event.clientY - rect.top) / rect.height)};
}

function commitMove(params) {
  if (mayMove()) request("move", {...params, search_intent: $("search-intent").value});
}

function move(params) {
  if (!mayMove()) return;
  if (immersive) immersive.select(params);
  else if (!immersiveRoute) commitMove(params);
}

function filter(page) {
  request("filter", {category: $("category").value, scene: $("scene").value.trim(),
    status: $("status").value, page});
}

async function review(index) {
  if (busy) return;
  busy = true;
  try {
    await showFrame(index);
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = false;
    controls();
  }
}

$("filters").addEventListener("submit", (event) => { event.preventDefault(); filter(0); });
$("prev-page").onclick = () => filter(state.filters.page - 1);
$("next-page").onclick = () => filter(state.filters.page + 1);
$("open").onclick = () => request("open", {id: $("task-list").value});
$("assistance").onclick = () => request("assistance", {enabled: !state.active.assistance});
$("timeline").onchange = (event) => review(Number(event.target.value));
$("latest").onclick = () => review(state.active.steps);
for (const id of ["next", "export", "undo", "restart", "skip", "edit", "save"]) {
  $(id).onclick = () => request(id);
}
$("stop").onclick = () => request("stop", {search_intent: $("search-intent").value});
$("egosphere").onclick = (event) => move(egoPoint(event));
$("egosphere").onpointermove = (event) => queuePreview(egoPoint(event));
$("egosphere").onpointerleave = clearPreview;
for (const button of movementButtons) {
  const params = button.dataset.nudge ? {nudge: button.dataset.nudge} : {turn: Number(button.dataset.turn)};
  button.onclick = () => move(params);
  button.onpointerenter = () => { if (!button.disabled) queuePreview(params); };
  button.onpointerleave = clearPreview;
}
document.addEventListener("keydown", (event) => {
  if (event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey
      || event.target.closest("input, select, textarea, [contenteditable]")) return;
  const turn = {a: -90, d: 90, b: 180}[event.key.toLowerCase()];
  if (turn && mayMove()) {
    event.preventDefault();
    move({turn});
  }
});
new ResizeObserver(drawNavigation).observe($("ego-navigation"));

async function start() {
  if (immersiveRoute) {
    try {
      const {ImmersiveAnnotator} = await import("/immersive.js");
      immersive = new ImmersiveAnnotator({
        preview: async (params) => {
          const response = await sendOperation("preview", params);
          const result = await response.json();
          if (!response.ok) throw new Error(result.error);
          return result;
        },
        commit: commitMove,
        toggleFree: enabled => request("free_browse", {enabled}),
        canMove: mayMove,
        showError: error => message(error, true),
        viewChanged: drawNavigation,
      });
    } catch (error) {
      message(`实验界面加载失败，请返回二维标注。 ${error.message}`, true);
      $("switch-surface").href = "/";
      $("switch-surface").textContent = "返回二维标注";
      return;
    }
  }
  request();
}
start();
