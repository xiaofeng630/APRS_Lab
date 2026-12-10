const byId = id => document.getElementById(id);
const canvas = byId("erp");
const context = canvas.getContext("2d");
const modeButtons = [...byId("modes").querySelectorAll("button")];
const degrees = value => `${value.toFixed(2)}°`;
const count = value => value.toLocaleString("zh-CN");
let data;
let index = 0;
let mode = "target";
let viewRequest = 0;
let sampleRequest = 0;
let saving = false;

function entries(parent, pairs) {
  parent.replaceChildren(...pairs.map(([key, value]) => {
    const entry = document.createElement("div");
    const label = document.createElement("dt");
    const field = document.createElement("dd");
    label.textContent = key;
    field.textContent = value;
    entry.append(label, field);
    return entry;
  }));
}

function showProgress() {
  const reviewed = data.samples.filter(sample => data.reviews[sample.item_id]?.verdict).length;
  byId("progress").textContent = `第 ${index + 1} / ${data.samples.length} 条 · 已复核 ${reviewed} 条`;
}

function drawPanorama(image, boundary) {
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  context.drawImage(image, 0, 0);
  if (!boundary) return;
  const scaleX = canvas.width / 360;
  const scaleY = canvas.height / 180;
  const line = (x1, y1, x2, y2) => {
    context.moveTo(x1 * scaleX, y1 * scaleY);
    context.lineTo(x2 * scaleX, y2 * scaleY);
  };
  context.beginPath();
  boundary.segments.forEach(segment => line(...segment));
  const [x, y] = boundary.center;
  for (const offset of [-360, 0, 360]) {
    line(x + offset - 1, y, x + offset + 1, y);
    line(x + offset, y - 1, x + offset, y + 1);
  }
  context.lineJoin = "round";
  context.strokeStyle = "#141713";
  context.lineWidth = canvas.width / 300;
  context.stroke();
  context.strokeStyle = "#ffe171";
  context.lineWidth = canvas.width / 550;
  context.stroke();
}

function loadPanorama(sample) {
  const request = ++sampleRequest;
  canvas.hidden = true;
  byId("erp-info").textContent = "";
  byId("erp-status").textContent = "正在加载全景…";
  const image = new Image();
  image.onload = () => {
    if (request !== sampleRequest) return;
    drawPanorama(image, sample.boundary);
    canvas.hidden = false;
    byId("erp-status").textContent = "";
    byId("erp-info").textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
  };
  image.onerror = () => {
    if (request === sampleRequest) byId("erp-status").textContent = "全景图读取失败。";
  };
  image.src = `/image/${index}/erp`;
}

function loadPerspective() {
  const request = ++viewRequest;
  const preview = byId("perspective");
  const fov = data.fovs[mode] ?? data.samples[index].target_bfov.slice(2);
  byId("fov-size").textContent = fov.map(degrees).join(" × ");
  modeButtons.forEach(button => button.setAttribute("aria-pressed", button.dataset.mode === mode));
  preview.hidden = true;
  byId("view-status").textContent = "正在渲染透视图…";
  const image = new Image();
  image.onload = () => {
    if (request !== viewRequest) return;
    image.id = preview.id;
    image.alt = preview.alt;
    preview.replaceWith(image);
    byId("view-status").textContent = "";
  };
  image.onerror = () => {
    if (request === viewRequest) byId("view-status").textContent = "透视图渲染失败。";
  };
  image.src = `/image/${index}/${mode}`;
}

function showSample(next) {
  index = next;
  const sample = data.samples[index];
  const review = data.reviews[sample.item_id];
  const labels = ["yaw", "pitch", "x_fov", "y_fov"];
  byId("sample").value = index;
  byId("prev").disabled = index === 0;
  byId("next").disabled = index === data.samples.length - 1;
  byId("description").textContent = sample.target_ref;
  byId("source-path").textContent = sample.image_path;
  byId("seam").textContent = sample.boundary.crosses_seam ? "跨越 ±180° 接缝" : "";
  entries(byId("metadata"), [
    ...labels.map((label, axis) => [label, degrees(sample.target_bfov[axis])]),
    ["difficulty", sample.difficulty],
    ["quality_score", sample.quality_score],
  ]);
  byId("verdict").value = review?.verdict ?? "";
  byId("note").value = review?.note ?? "";
  byId("save-status").textContent = "";
  showProgress();
  loadPanorama(sample);
  loadPerspective();
}

function showStats(stats) {
  const totals = document.createElement("dl");
  entries(totals, [
    ["测试记录", count(stats.rows)],
    ["任务类型", count(Object.keys(stats.task_counts).length)],
    ["BFOV 任务", count(stats.grounding_rows)],
  ]);
  totals.className = "totals";
  byId("totals").replaceWith(totals);
  entries(byId("tasks"), Object.entries(stats.task_counts));
  const labels = {image_path: "任务发布图像", scene_id: "场景 ID", original_image_path: "全景源路径"};
  entries(byId("panoramas"), Object.entries(labels).map(([key, label]) => [
    label, `${count(stats.all_panoramas[key])} / ${count(stats.grounding_panoramas[key])}`,
  ]));
  const legend = document.createElement("p");
  legend.className = "muted";
  legend.textContent = "完整测试集 / BFOV 子集";
  byId("panoramas").after(legend);
  if (stats.size_distribution) {
    const { x_fov: width, y_fov: height } = stats.size_distribution;
    entries(byId("quantiles"), Object.entries(width.quantiles_deg).map(([key, value]) => [
      key, `${degrees(value)} × ${degrees(height.quantiles_deg[key])}`,
    ]));
    byId("exceeds").textContent = `BFOV 尺寸至少一轴超过实机 FOV 的有 ${stats.exceeds_fov.camera} 条，超过 HOS FOV 的有 ${stats.exceeds_fov.hos} 条。共有 ${stats.crosses_seam} 条跨缝。`;

    const histogram = byId("histogram");
    for (const label of ["区间", "x_fov（条）", "y_fov（条）"]) {
      const header = document.createElement("strong");
      header.textContent = label;
      histogram.append(header);
    }
    const max = Math.max(...width.histogram, ...height.histogram);
    stats.bins_deg.slice(0, -1).forEach((bound, bin) => {
      const label = document.createElement("span");
      label.textContent = `${bound}–${stats.bins_deg[bin + 1]}°`;
      histogram.append(label);
      for (const value of [width.histogram[bin], height.histogram[bin]]) {
        const row = document.createElement("div");
        row.className = "bar-row";
        const track = document.createElement("span");
        track.className = "bar-track";
        const bar = document.createElement("span");
        bar.className = "bar";
        bar.style.width = `${100 * value / max}%`;
        track.append(bar);
        row.append(track, count(value));
        histogram.append(row);
      }
    });
  } else {
    byId("quantiles").textContent = "测试集中没有 BFOV 记录。";
    byId("histogram").previousElementSibling.hidden = true;
  }
  byId("stats").hidden = false;
}

async function save(event) {
  event.preventDefault();
  if (saving) return;
  const sampleIndex = index;
  const item = data.samples[sampleIndex];
  const verdict = byId("verdict").value;
  const note = byId("note").value.trim();
  if (!verdict && note) {
    byId("save-status").textContent = "填写备注时，请选择一个复核结论。";
    return;
  }
  byId("save").disabled = true;
  saving = true;
  byId("save-status").textContent = "正在保存…";
  try {
    const response = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ index: sampleIndex, verdict, note }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data.reviews[item.item_id] = await response.json();
    showProgress();
    if (index === sampleIndex) byId("save-status").textContent = verdict ? "已保存" : "已恢复为待复核";
  } catch (error) {
    if (index === sampleIndex) byId("save-status").textContent = `保存失败（${error.message}）`;
  } finally {
    saving = false;
    byId("save").disabled = false;
  }
}

async function init() {
  try {
    const response = await fetch("/api/data");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
    if (data.training) return initTrain(data);
    showStats(data.stats);
    if (!data.samples.length) {
      byId("startup").textContent = "没有找到与 image_path 匹配的本地 BFOV 样本。";
      return;
    }
    data.samples.forEach((sample, i) => {
      byId("sample").add(new Option(`${i + 1}. ${sample.target_ref}`, i));
    });
    byId("prev").onclick = () => showSample(index - 1);
    byId("next").onclick = () => showSample(index + 1);
    byId("sample").onchange = event => showSample(Number(event.target.value));
    modeButtons.forEach(button => button.onclick = () => {
      mode = button.dataset.mode;
      loadPerspective();
    });
    byId("review").onsubmit = save;
    byId("startup").hidden = true;
    byId("viewer").hidden = false;
    showSample(0);
  } catch (error) {
    byId("startup").textContent = `读取样本失败（${error.message}）`;
  }
}

document.addEventListener("DOMContentLoaded", init);
