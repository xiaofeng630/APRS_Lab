const el = id => document.getElementById(id);
const degrees = value => `${value.toFixed(2)}°`;
const metric = value => value == null ? "缺失" : value.toFixed(3);
let catalog, shard, scenes, sceneIndex, targetIndex, targets;
let pan = 0, tilt = 0;
let sceneRequest, viewRequest, timer, imageUrl;

function sceneUrl(action, params) {
  const query = new URLSearchParams({ shard, ...params });
  return `/scene/${sceneIndex}/${action}?${query}`;
}

async function get(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response;
}

function queueView() {
  clearTimeout(timer);
  viewRequest?.abort();
  el("heading-marker").style.left = `${(pan + 180) / 3.6}%`;
  el("heading-marker").style.top = `${(90 - tilt) / 1.8}%`;
  el("visibility").textContent = targetIndex == null ? "" : "正在计算目标可见比例…";
  el("view-status").textContent = "正在渲染…";
  timer = setTimeout(renderView, 80);
}

async function renderView() {
  const request = new AbortController();
  viewRequest = request;
  const pose = { pan, tilt };
  if (targetIndex != null) pose.target = targetIndex;
  try {
    const response = await get(sceneUrl("view", pose), request.signal);
    const url = URL.createObjectURL(await response.blob());
    if (request.signal.aborted) {
      URL.revokeObjectURL(url);
      return;
    }
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = url;
    el("view-image").src = url;
    el("view-image").hidden = false;
    el("view-status").textContent = "";
    const fraction = response.headers.get("X-Visible-Fraction");
    el("visibility").textContent = fraction == null ? "" :
      `目标 ${targetIndex + 1} 的掩码可见比例 ${(Number(fraction) * 100).toFixed(1)}%`;
  } catch (error) {
    if (request.signal.aborted) return;
    el("view-image").hidden = true;
    el("visibility").textContent = "";
    el("view-status").textContent = `渲染失败（${error.message}）`;
  }
}

function setPose(nextPan, nextTilt) {
  pan = nextPan;
  tilt = nextTilt;
  el("pan").value = pan.toFixed(2);
  el("tilt").value = tilt.toFixed(2);
  el("pan-slider").value = pan;
  el("tilt-slider").value = tilt;
  queueView();
}

function focusTarget(index) {
  targetIndex = index;
  document.querySelectorAll("[data-target]").forEach(button => {
    button.setAttribute("aria-pressed", Number(button.dataset.target) === index);
  });
  setPose(...targets[index].bfov.slice(0, 2));
}

function targetButton(index) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.target = index;
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => focusTarget(index);
  return button;
}

function showTargets() {
  for (const [index, target] of targets.entries()) {
    const title = `${index + 1}. ${target.label || target.id}`;
    const description = target.caption_brief || target.caption_dense || target.reground_query || "无自然语言描述";
    const [left, top, right, bottom] = target.box;
    const segments = right < left
      ? [[left, 1, "seam-start"], [0, right, "seam-end"]]
      : [[left, right, ""]];
    for (const [start, end, seam] of segments) {
      if (start === end) continue;
      const box = targetButton(index);
      box.className = `box ${seam}`;
      Object.assign(box.style, { left: `${100 * start}%`, top: `${100 * top}%`,
        width: `${100 * (end - start)}%`, height: `${100 * (bottom - top)}%` });
      box.title = `${title} · ${description}`;
      box.setAttribute("aria-label", title);
      const label = document.createElement("span");
      label.textContent = index + 1;
      label.setAttribute("aria-hidden", "true");
      box.append(label);
      el("boxes").append(box);
    }
    const card = document.createElement("article");
    card.className = "target-card";
    const button = targetButton(index);
    button.textContent = title;
    card.append(button);
    for (const text of new Set([description, target.caption_dense, target.reground_query])) {
      if (!text) continue;
      const paragraph = document.createElement("p");
      paragraph.textContent = text;
      card.append(paragraph);
    }
    const info = document.createElement("p");
    info.className = "metrics";
    const [yaw, pitch, width, height] = target.bfov.map(degrees);
    info.textContent = `BFoV ${width} × ${height} · Pan ${yaw} · Tilt ${pitch}`;
    const quality = document.createElement("p");
    quality.className = "metrics";
    quality.textContent = `检测置信度 ${metric(target.confidence)} · 重新定位一致性 IoU ${metric(target.consistency_iou)}`;
    card.append(info, quality);
    el("targets").append(card);
  }
  const sizes = new Set(targets.map(target => target.annotation_size.join(" × ")));
  el("annotation-sizes").textContent = sizes.size ? `标注网格 ${[...sizes].join(" / ")}` : "";
  el("targets-heading").textContent = `目标标注（${targets.length}）`;
  if (!targets.length) el("targets").textContent = "这张全景图没有目标标注。";
}

async function showScene(index) {
  sceneRequest?.abort();
  viewRequest?.abort();
  clearTimeout(timer);
  const request = new AbortController();
  sceneRequest = request;
  sceneIndex = index;
  targetIndex = null;
  const scene = scenes[index];
  el("scene").value = index;
  el("prev").disabled = index === 0;
  el("next").disabled = index === scenes.length - 1;
  el("count").textContent = `${index + 1} / ${scenes.length} 张 · ${scene.count} 个目标`;
  el("resolution").textContent = `${scene.width} × ${scene.height}`;
  el("erp-image").removeAttribute("src");
  el("erp-image").src = sceneUrl("erp");
  el("annotations").href = sceneUrl("annotations");
  el("annotations").target = "_blank";
  el("annotations").rel = "noopener";
  const provenance = [...new Set([scene.source, scene.data_source].filter(Boolean))];
  el("scene-source").textContent = `图像来源 ${provenance.join(" · ")}`;
  el("scene-source").title = scene.source_path ?? "";
  for (const id of ["boxes", "targets", "visibility", "annotation-sizes", "view-status"]) {
    el(id).replaceChildren();
  }
  el("targets-heading").textContent = "目标标注";
  el("view-image").hidden = true;
  el("heading-marker").hidden = true;
  el("scene-status").textContent = "正在读取目标标注…";
  el("pose").inert = true;
  try {
    const response = await get(sceneUrl("targets"), request.signal);
    const sceneTargets = await response.json();
    if (request.signal.aborted) return;
    targets = sceneTargets;
    showTargets();
    el("scene-status").textContent = "";
    el("pose").inert = false;
    el("heading-marker").hidden = false;
    if (targets.length) focusTarget(0);
    else setPose(0, 0);
  } catch (error) {
    if (!request.signal.aborted) el("scene-status").textContent = `读取目标失败（${error.message}）`;
  }
}

function showShard(id) {
  shard = id;
  scenes = catalog.shards[shard].scenes;
  el("shard").value = shard;
  el("scene").replaceChildren(...scenes.map((scene, i) => new Option(scene.name, i)));
  showScene(0);
}

async function init() {
  try {
    catalog = await (await get("/api/data")).json();
    const shards = Object.keys(catalog.shards);
    shards.forEach(id => el("shard").add(new Option(id, id)));
    el("shard").onchange = () => showShard(el("shard").value);
    el("fov").textContent = catalog.fov.map(degrees).join(" × ");
    el("scene").onchange = () => showScene(Number(el("scene").value));
    el("prev").onclick = () => showScene(sceneIndex - 1);
    el("next").onclick = () => showScene(sceneIndex + 1);
    const applyInputs = () => {
      if (el("pose").reportValidity()) setPose(el("pan").valueAsNumber, el("tilt").valueAsNumber);
    };
    el("pose").onsubmit = event => {
      event.preventDefault();
      applyInputs();
    };
    el("pan").onchange = el("tilt").onchange = applyInputs;
    el("pan-slider").oninput = () => setPose(el("pan-slider").valueAsNumber, tilt);
    el("tilt-slider").oninput = () => setPose(pan, el("tilt-slider").valueAsNumber);
    el("startup").hidden = true;
    el("viewer").hidden = false;
    showShard(shards[0]);
  } catch (error) {
    el("startup").textContent = `读取样本失败（${error.message}）`;
  }
}

init();
