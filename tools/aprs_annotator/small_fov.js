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
  const pending = state?.filters.page ?? 0;
  for (const id of buttons) $(id).disabled = busy;
  $("open").disabled ||= !$("task-list").value;
  $("prev-page").disabled ||= pending === 0;
  $("next-page").disabled ||= (pending + 1) * 50 >= (state?.match_count ?? 0);
  $("stop").disabled ||= status !== "draft" || reviewing || !imagesReady;
  $("undo").disabled ||= !active || closed || (status === "draft" && active.steps === 0);
  $("restart").disabled ||= !active || closed;
  $("skip").disabled ||= !active || closed;
  $("edit").disabled ||= !closed && status !== "failed";
  $("save").disabled ||= status !== "ready" && status !== "failed";
  $("latest").disabled ||= !reviewing;
  $("timeline").disabled = busy;
  $("egosphere").setAttribute("aria-disabled", String(busy || !imagesReady || reviewing || status !== "draft"));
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
  controls();
  await Promise.all([loadImage("rgb", index), loadImage("egosphere", index)]);
  imagesReady = true;
}

async function render(next) {
  const selectedTask = $("task-list").value;
  state = next;
  const {active, filters, progress} = state;
  $("progress").textContent =
    `完成 ${progress.completed ?? 0} / ${state.total} · 草稿 ${(progress.draft ?? 0) + (progress.ready ?? 0)}`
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
  $("mode").textContent = active.assistance ? "辅助标注" : active.assisted ? "第一人称 · 曾使用辅助" : "第一人称";
  $("assistance").textContent = active.assistance ? "返回第一人称" : "进入辅助标注";
  options($("timeline"), active.timeline.map((frame, i) =>
    [String(i), `${i + 1} · ${angles(frame.pose)}${actionText(frame.action)}`]), String(active.steps));

  $("aids").hidden = !active.assistance;
  if (!active.assistance) {
    $("panorama").removeAttribute("src");
    $("target_view").removeAttribute("src");
  }
  await Promise.all([showFrame(active.steps), ...(active.assistance
    ? [loadImage("panorama"), loadImage("target_view")] : [])]);
}

async function request(operation, params = {}) {
  if (busy) return;
  busy = true;
  controls();
  try {
    const response = operation ? await fetch("/api/operation", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.revision, operation, ...params}),
    }) : await fetch("/api/state");
    const result = await response.json();
    if (!response.ok) {
      if (response.status === 409 || response.status >= 500) {
        await render(await (await fetch("/api/state")).json());
      }
      throw new Error(result.error);
    }
    await render(result);
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = false;
    controls();
  }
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
for (const id of ["next", "export", "undo", "restart", "skip", "edit", "stop", "save"]) {
  $(id).onclick = () => request(id);
}
$("egosphere").onclick = (event) => {
  if ($("egosphere").getAttribute("aria-disabled") === "true") return;
  const rect = event.currentTarget.getBoundingClientRect();
  request("move", {u: (event.clientX - rect.left) / rect.width, v: (event.clientY - rect.top) / rect.height});
};
request();
