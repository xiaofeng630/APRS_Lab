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
let previewMoves = Promise.resolve();
let drawingStart;
let box;
const sourceImage = byId("source-image");
const boxOutlines = byId("source-panorama").querySelectorAll(".box-outline");
const previewFields = {
  yaw_deg: byId("preview-yaw"),
  pitch_deg: byId("preview-pitch"),
  hfov_deg: byId("preview-hfov"),
  vfov_deg: byId("preview-vfov"),
};
let referenceUrl;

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
  if (state.preview) {
    byId("preview-save").disabled = pending || !viewReady;
    return;
  }
  if (state.sample_mode) {
    byId("sample-picker").disabled = pending;
    byId("sample-start-controls").disabled = pending || Boolean(state.problem);
    byId("sample-move-controls").disabled = pending || !viewReady || Boolean(state.problem) || state.stopped;
    if (state.sample_setup) return;
  }
  if (state.setup) {
    byId("setup-controls").disabled = pending || !viewReady;
    byId("start").disabled = !box;
    byId("yaw").disabled = byId("pitch").disabled = byId("random-pose").checked;
    return;
  }
  const canAnnotate = !pending && viewReady && !state.problem;
  for (const button of buttons) {
    switch (button.dataset.operation) {
      case "skip": button.hidden = state.retry || state.sample_mode; button.disabled = pending || button.hidden; break;
      case "undo": button.disabled = !canAnnotate || !state.actions; break;
      case "save": button.disabled = !canAnnotate || (state.retry ? !state.stopped : !state.actions); break;
      case "stop": button.disabled = !canAnnotate || state.stopped || (state.local && !state.can_stop); break;
      default: button.disabled = !canAnnotate;
    }
  }
  byId("options").disabled = !canAnnotate;
  byId("panorama").firstElementChild?.setAttribute("aria-disabled", String(!canAnnotate || state.stopped));
}

async function show(next) {
  viewReady = false;
  const previous = state;
  state = next;
  byId("setup").hidden = !next.setup;
  byId("task").hidden = next.done || next.setup || next.preview || next.sample_setup;
  byId("preview").hidden = !next.preview;
  byId("sample-controls").hidden = !next.sample_mode;
  if (next.sample_mode) {
    const select = byId("sample-file");
    select.replaceChildren(...next.samples.map(({id, saved, drafts}) => new Option(
      `${id} · 已保存 ${saved}${drafts ? " · 有草稿" : ""}`, id)));
    select.value = next.filename;
    byId("sample-form").hidden = !next.sample_setup;
    if (next.sample_setup) {
      byId("progress").textContent = next.filename;
      byId("sample-description").textContent = next.instruction ?? "";
      byId("sample-reference-poses").textContent = next.default_initial
        ? `默认初始 ${orientation(next.default_initial)} · 目标参考 ${orientation(next.final)}` : "";
      byId("sample-initial-mode").value = "default";
      byId("sample-yaw").value = next.default_initial?.yaw_deg ?? 0;
      byId("sample-pitch").value = next.default_initial?.pitch_deg ?? 0;
      updateSampleInitial();
      if (next.problem) message(next.problem, true);
      updateControls();
      return;
    }
  }
  if (next.preview) {
    byId("heading").textContent = document.title = "云台视角预览";
    byId("progress").textContent = next.filename;
    updateControls();
    const img = new Image();
    img.alt = views.rgb;
    img.src = `/view/rgb?rev=${next.revision}`;
    await img.decode();
    byId("preview-rgb").replaceChildren(img);
    for (const [name, input] of Object.entries(previewFields)) {
      input.value = Number(next.current[name].toFixed(6));
    }
    byId("preview-link").checked = next.fov_linked;
    byId("preview-pose").textContent = `Yaw ${angle(next.current.yaw_deg)} · Pitch ${angle(next.current.pitch_deg)}
      · HFOV ${angle(next.current.hfov_deg)} · VFOV ${angle(next.current.vfov_deg)}`;
    viewReady = true;
    return;
  }
  if (next.setup) {
    byId("progress").textContent = "自采全景 · 创建任务";
    if (!previous?.setup) byId("task-form").reset();
    if (!previous?.setup || previous.filename !== next.filename) {
      drawingStart = box = undefined;
      drawBox();
    }
    const select = byId("source-file");
    select.replaceChildren(...next.images.map((filename) => new Option(filename, filename)));
    select.value = next.filename;
    updateControls();
    const src = `/view/source.jpg?rev=${next.revision}`;
    if (sourceImage.getAttribute("src") !== src) sourceImage.src = src;
    await sourceImage.decode();
    viewReady = true;
    return;
  }
  if (next.retry) {
    const superseded = next.superseded ? ` · 已有成功 ${next.superseded}` : "";
    byId("progress").textContent = `待标注总数 ${next.total} · 已标注 ${next.annotated} · 剩余 ${next.remaining}${superseded}`;
  }
  if (next.done) {
    if (!next.retry) byId("progress").textContent = `已处理全部 ${next.total} 条训练样本`;
    return;
  }
  if (next.sample_mode) byId("progress").textContent = `${next.filename} · ${next.trajectory}`;
  else if (next.local) byId("progress").textContent = `${next.filename} · 任务 ${next.row + 1}`;
  else if (!next.retry) byId("progress").textContent = `第 ${next.row + 1} / ${next.total} 条 · Parquet 行 ${next.row}`;
  byId("retry-task").hidden = !next.retry;
  if (next.retry) byId("retry-task").textContent = `${next.split} · Parquet 行 ${next.row} · ${next.bucket}`;
  byId("instruction").textContent = next.instruction ?? "—";
  byId("instruction-label").textContent = next.local ? "目标描述" : "英文原文";
  byId("instruction").lang = next.local ? "" : "en";
  byId("translation").hidden = Boolean(next.local);
  byId("instruction-zh").textContent = next.instruction_zh || "暂无中文译文";
  byId("initial").textContent = orientation(next.initial);
  byId("current").textContent = orientation(next.current);
  byId("final-stat").hidden = !next.sample_mode;
  byId("final").textContent = orientation(next.final);
  byId("sample-move-form").hidden = !next.sample_mode;
  if (next.sample_mode && next.current) {
    byId("move-yaw").value = Number(next.current.yaw_deg.toFixed(6));
    byId("move-pitch").value = Number(next.current.pitch_deg.toFixed(6));
  }
  byId("moves").textContent = next.moves;
  byId("coverage").textContent = pct(next.coverage);
  byId("visibility").textContent = next.local
    ? `${pct(next.box_visibility)}（STOP 需达到 ${pct(next.threshold)}）`
    : next.retry ? `${pct(next.box_visibility)}（参考 ${pct(next.threshold)}）` : pct(next.box_visibility);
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
    if (option.name === "visibility") option.closest("label").hidden = next.retry || next.local;
  }
  byId("task").querySelector('[data-operation="save"]').textContent = next.sample_mode
    ? "保存轨迹" : next.local ? "保存并新建任务" : "保存并进入下一条";
  updateControls();
  if (next.problem) {
    message(`当前任务无法加载：${next.problem}。${next.retry ? "" : "可跳过此任务。"}`, true);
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

function imagePoint(image, event) {
  const rect = image.getBoundingClientRect();
  const normalize = (value) => Math.max(0, Math.min(1, value));
  return {
    u: normalize((event.clientX - rect.left) / rect.width),
    v: normalize((event.clientY - rect.top) / rect.height),
  };
}

function drawBox() {
  const [left, top, right, bottom] = box ?? [0, 0, 0, 0];
  const segments = byId("wrap-box").checked ? [[0, left], [right, 1]] : [[left, right]];
  boxOutlines.forEach((outline, index) => {
    const span = segments[index];
    outline.hidden = !box || !span || span[0] === span[1];
    if (outline.hidden) return;
    outline.style.left = `${span[0] * 100}%`;
    outline.style.width = `${(span[1] - span[0]) * 100}%`;
    outline.style.top = `${top * 100}%`;
    outline.style.height = `${(bottom - top) * 100}%`;
  });
}

sourceImage.addEventListener("pointerdown", (event) => {
  if (!viewReady || pending || !event.isPrimary || event.button !== 0) return;
  sourceImage.setPointerCapture(event.pointerId);
  drawingStart = imagePoint(sourceImage, event);
  box = undefined;
  drawBox();
  updateControls();
});

function updateBox(event) {
  const {u, v} = imagePoint(sourceImage, event);
  const {u: startU, v: startV} = drawingStart;
  box = [Math.min(u, startU), Math.min(v, startV), Math.max(u, startU), Math.max(v, startV)];
  drawBox();
}

sourceImage.addEventListener("pointermove", (event) => {
  if (drawingStart && event.isPrimary) updateBox(event);
});
sourceImage.addEventListener("pointerup", (event) => {
  if (!drawingStart || !event.isPrimary) return;
  updateBox(event);
  drawingStart = undefined;
  if (box[0] === box[2] || box[1] === box[3]) box = undefined;
  drawBox();
  updateControls();
});
sourceImage.addEventListener("lostpointercapture", () => {
  if (!drawingStart) return;
  drawingStart = box = undefined;
  drawBox();
  updateControls();
});

byId("wrap-box").addEventListener("change", drawBox);
byId("random-pose").addEventListener("change", updateControls);
byId("source-file").addEventListener("change", (event) => run("select_image", {filename: event.target.value}));
byId("task-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!box || drawingStart || !viewReady) return;
  const [left, top, right, bottom] = box;
  run("start", {
    box: byId("wrap-box").checked ? [right, top, left, bottom] : box,
    description: byId("description").value,
    random: byId("random-pose").checked,
    yaw: byId("yaw").valueAsNumber,
    pitch: byId("pitch").valueAsNumber,
  });
});

function updateSampleInitial() {
  const manual = byId("sample-initial-mode").value === "manual";
  for (const label of document.querySelectorAll(".sample-manual")) {
    label.hidden = !manual;
    label.querySelector("input").disabled = !manual;
  }
}
byId("sample-file").addEventListener("change", (event) =>
  run("select_sample", {filename: event.target.value}));
byId("sample-initial-mode").addEventListener("change", updateSampleInitial);
byId("sample-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run("start_sample", {
    initial_mode: byId("sample-initial-mode").value,
    yaw: byId("sample-yaw").valueAsNumber,
    pitch: byId("sample-pitch").valueAsNumber,
  });
});
byId("sample-move-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const yaw = byId("move-yaw").valueAsNumber;
  const pitch = byId("move-pitch").valueAsNumber;
  run("move", {u: (yaw + 180) / 360, v: (90 - pitch) / 180});
});

byId("panorama").addEventListener("click", (event) => {
  if (!viewReady || pending || state.stopped || event.target.tagName !== "IMG") return;
  run("move", imagePoint(event.target, event));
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

function savePreview() {
  if (!state?.preview || !viewReady || pending) return;
  const link = document.createElement("a");
  link.href = `/view/preview.zip?rev=${state.revision}`;
  link.download = state.download_name;
  link.click();
}

byId("preview-save").addEventListener("click", savePreview);
function queuePreview(operation, details) {
  previewMoves = previewMoves.then(() => run(operation, details));
}

byId("preview-link").addEventListener("change", (event) => queuePreview("link_fov", {enabled: event.target.checked}));

for (const [name, input] of Object.entries(previewFields)) {
  input.addEventListener("change", () => queuePreview("set_parameter", {name, value: input.valueAsNumber}));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") input.blur();
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    const value = Number((input.valueAsNumber + (event.key === "ArrowUp" ? 0.1 : -0.1)).toFixed(6));
    if (!Number.isFinite(value)) return;
    input.value = value;
    queuePreview("set_parameter", {name, value});
  });
}

byId("preview-reference").addEventListener("change", async (event) => {
  const input = event.target;
  const [file] = input.files;
  if (!file) return;
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.alt = "真实云台 RGB 参考图";
  image.src = url;
  try {
    await image.decode();
    if (input.files[0] !== file) {
      URL.revokeObjectURL(url);
      return;
    }
    byId("reference-rgb").replaceChildren(image);
    byId("reference-size").textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
    if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    referenceUrl = url;
    message("");
  } catch {
    URL.revokeObjectURL(url);
    if (input.files[0] === file) message("参考图加载失败，请选择可打开的图像文件。", true);
  }
});

document.addEventListener("keydown", (event) => {
  if (!state?.preview || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey
      || event.target instanceof HTMLInputElement) return;
  const directions = {ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down"};
  if (Object.hasOwn(directions, event.key)) {
    event.preventDefault();
    if (!event.repeat || !pending) {
      queuePreview("nudge", {direction: directions[event.key], fine: event.shiftKey});
    }
  } else if (event.key.toLowerCase() === "s" && !event.repeat) {
    event.preventDefault();
    savePreview();
  }
});

run();
