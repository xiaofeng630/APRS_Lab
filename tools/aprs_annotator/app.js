"use strict";

const byId = (id) => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-operation]")];
const options = [...document.querySelectorAll("#options input")];
const views = {
  panorama: "交互式标注全景图",
  rgb: "当前视角 RGB",
  target_view: "目标参考视角",
  egosphere: "历史 EgoSphere",
};
let state;
let pending = false;
let viewReady = false;

function message(text, error = false) {
  const element = byId("message");
  element.textContent = text;
  element.classList.toggle("error", error);
}

function angle(value) {
  return value === null ? "—" : `${Number(value.toFixed(6))}°`;
}

function orientation(value) {
  return value ? `${angle(value.yaw_deg)} / ${angle(value.pitch_deg)}` : "—";
}

const pct = (value) => value === null ? "—" : `${(100 * value).toFixed(2)}%`;

function updateControls() {
  if (!state || state.done) return;
  const canAnnotate = !pending && viewReady && !state.problem;
  for (const button of buttons) {
    switch (button.dataset.operation) {
      case "skip": button.hidden = state.retry; button.disabled = pending || state.retry; break;
      case "undo": button.disabled = !canAnnotate || !state.actions; break;
      case "save": button.disabled = !canAnnotate || (state.retry ? !state.stopped : !state.actions); break;
      case "stop": button.disabled = !canAnnotate || state.stopped; break;
      default: button.disabled = !canAnnotate;
    }
  }
  byId("options").disabled = !canAnnotate;
  byId("panorama").firstElementChild?.setAttribute("aria-disabled", String(!canAnnotate || state.stopped));
}

async function show(next) {
  viewReady = false;
  state = next;
  byId("task").hidden = next.done;
  if (next.retry) {
    const superseded = next.superseded ? ` · 已有成功 ${next.superseded}` : "";
    byId("progress").textContent = `待标注总数 ${next.total} · 已标注 ${next.annotated} · 剩余 ${next.remaining}${superseded}`;
  }
  if (next.done) {
    if (!next.retry) byId("progress").textContent = `已处理全部 ${next.total} 条训练样本`;
    return;
  }
  if (!next.retry) byId("progress").textContent = `第 ${next.row + 1} / ${next.total} 条 · Parquet 行 ${next.row}`;
  byId("retry-task").hidden = !next.retry;
  if (next.retry) byId("retry-task").textContent = `${next.split} · Parquet 行 ${next.row} · ${next.bucket}`;
  byId("instruction").textContent = next.instruction ?? "—";
  byId("instruction-zh").textContent = next.instruction_zh || "暂无中文译文";
  byId("initial").textContent = orientation(next.initial);
  byId("current").textContent = orientation(next.current);
  byId("moves").textContent = next.moves;
  byId("coverage").textContent = pct(next.coverage);
  byId("visibility").textContent = next.retry
    ? `${pct(next.box_visibility)}（参考 ${pct(next.threshold)}）` : pct(next.box_visibility);
  byId("visibility-stat").hidden = !next.display.visibility;
  byId("mode").textContent = next.display.panorama ? "完整全景" : "盲搜";
  byId("hint").textContent = next.stopped ? "已记录 STOP。可保存轨迹或撤销确认。"
    : "点击图中任意位置移动。青色轮廓表示当前视野。";
  byId("views").hidden = Boolean(next.problem);
  byId("views").classList.toggle("retry-views", next.retry);
  const targetPanel = byId("target-view-panel");
  if (!next.display.target_view) {
    targetPanel.hidden = true;
    byId("target_view").replaceChildren();
  }
  for (const option of options) {
    option.checked = next.display[option.name];
    if (option.name === "visibility") option.closest("label").hidden = next.retry;
  }
  updateControls();
  if (next.problem) {
    message(`当前任务无法加载：${next.problem}。${next.retry ? "" : "可跳过此行。"}`, true);
    return;
  }
  if (next.current) {
    const images = Object.entries(views)
      .filter(([kind]) => kind !== "target_view" || next.display.target_view)
      .map(([kind, description]) => {
        const img = new Image();
        img.alt = description;
        img.draggable = false;
        img.src = `/view/${kind}?rev=${next.revision}`;
        return [kind, img];
      });
    await Promise.all(images.map(([, img]) => img.decode()));
    images.forEach(([kind, img]) => byId(kind).replaceChildren(img));
    targetPanel.hidden = !next.display.target_view;
    viewReady = true;
  }
}

async function readState(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function run(operation, details = {}) {
  if (pending) return;
  pending = true;
  updateControls();
  message(operation ? "正在更新…" : "正在读取进度…");
  try {
    const next = operation ? await readState("/api/operation", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.revision, operation, ...details}),
    }) : await readState("/api/state");
    message(operation === "save" ? (next.retry ? "轨迹已保存，等待人工审核。" : "轨迹已保存。")
      : operation === "skip" ? "已跳过该任务。" : "");
    await show(next);
  } catch (error) {
    const reason = error instanceof DOMException ? "画面加载失败" : error.message;
    message(reason, true);
    if (operation) {
      try {
        await show(await readState("/api/state"));
      } catch {
        message(`${reason}。请刷新页面恢复标注。`, true);
      }
    }
  } finally {
    pending = false;
    updateControls();
  }
}

byId("panorama").addEventListener("click", (event) => {
  if (!viewReady || pending || state.stopped || event.target.tagName !== "IMG") return;
  const rect = event.target.getBoundingClientRect();
  const normalize = (value) => Math.max(0, Math.min(1, value));
  run("move", {
    u: normalize((event.clientX - rect.left) / rect.width),
    v: normalize((event.clientY - rect.top) / rect.height),
  });
});

for (const option of options) {
  option.addEventListener("change", () => run("display", {name: option.name, enabled: option.checked}));
}

for (const button of buttons) {
  button.addEventListener("click", () => {
    const operation = button.dataset.operation;
    if (operation === "reset" && state.actions && !window.confirm("清空当前任务的动作并回到初始视角？")) return;
    run(operation);
  });
}

run();
