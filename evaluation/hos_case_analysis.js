const {cases, reasons, id:analysisId} = data.case_analysis;
const groupNames = {only_small:"仅 EXP006 小 FOV 完成", only_large:"仅 EXP007 大 FOV 完成"};
const storageKey = "hos-case-analysis:" + analysisId;
const defaultAnnotations = {...annotations};
let reviews = {};
try {
  const saved = JSON.parse(localStorage.getItem(storageKey) ?? "{}");
  reviews = Object.fromEntries(Object.entries(saved ?? {}).filter(([id, review]) => validReview(id, review)));
} catch {
  $("save-status").textContent = "浏览器存储不可用，请导出 JSON 备份。";
}

function applyTargets() {
  for (const id of Object.keys(cases)) {
    const target = reviews[id] ? reviews[id].target : defaultAnnotations[id];
    if (target) annotations[id] = target;
    else delete annotations[id];
  }
}

function taskStatus(id) {
  return reviews[id]?.reviewed && annotations[id] ? "已审核" : "待人工审核";
}

function refreshProgress() {
  const ids = Object.keys(cases);
  const reviewed = ids.filter(id => taskStatus(id) === "已审核").length;
  const counts = Object.fromEntries(Object.keys(reasons).map(reason => [reason, 0]));
  for (const id of ids) {
    for (const reason of reviews[id]?.reasons ?? []) counts[reason]++;
  }
  $("review-progress").textContent = `全部 ${ids.length} 条 · 已审核 ${reviewed} · 待人工审核 ${ids.length - reviewed} · 原因可多选，汇总包含已保存的草稿标记`;
  $("reason-counts").replaceChildren(...Object.entries(reasons).map(([key, label]) =>
    element("li", `${label} · ${counts[key]} 条`)));
  for (const option of $("task").options) option.textContent = taskLabel(option.value);
}

function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(reviews));
    $("save-status").textContent = "已保存到此浏览器";
  } catch {
    $("save-status").textContent = "浏览器保存失败，请导出 JSON。";
  }
  refreshProgress();
}

function taskLabel(id) {
  return `${id} · ${tasks[id].instruction} · ${taskStatus(id)}`;
}

function syncFields() {
  const id = $("task").value;
  const review = reviews[id];
  $("case-notes").value = review?.notes ?? "";
  for (const input of $("reason-fields").querySelectorAll("input")) {
    input.checked = review?.reasons.includes(input.value) ?? false;
  }
  $("save-review").textContent = taskStatus(id) === "已审核" ? "退回待审核" : "标为已审核";
}

function storeReview(reviewed) {
  const id = $("task").value;
  reviews[id] = {
    target: annotations[id] ?? null,
    reasons: [...$("reason-fields").querySelectorAll("input:checked")].map(input => input.value),
    notes: $("case-notes").value,
    reviewed,
  };
  persist();
  $("save-review").textContent = reviewed ? "退回待审核" : "标为已审核";
}

function showMatchedPose() {
  const id = $("task").value;
  const [model, index] = $("matched-pose").value.split("/");
  const pose = cases[id].poses[model][Number(index)];
  $("matched-heading").textContent = `Yaw ${pose.yaw}° · Pitch ${pose.pitch}°`;
  $("matched-frames").replaceChildren(...Object.keys(names).map(tag =>
    picture(names[tag], pose.images[tag])));
}

function selectCase() {
  const menu = $("task");
  const id = menu.value;
  $("previous-case").disabled = menu.selectedIndex === 0;
  $("next-case").disabled = menu.selectedIndex === menu.options.length - 1;
  const url = new URL(location.href);
  url.searchParams.set("task", id);
  history.replaceState(null, "", url);
  const entry = cases[id];
  const options = [];
  for (const [model, poses] of Object.entries(entry.poses)) {
    for (const [i, pose] of poses.entries()) {
      options.push(new Option(`${names[model]} · 画面 ${i} · (${pose.yaw}°, ${pose.pitch}°)`, `${model}/${i}`));
    }
  }
  $("matched-pose").replaceChildren(...options);
  $("matched-pose").value = `${entry.winner}/${entry.poses[entry.winner].length - 1}`;
  const reason = tracks[entry.loser][id].end_reason;
  $("trajectory-facts").textContent =
    `${groupNames[entry.group]} · 未完成轨迹终止原因 ${reason} · 重访画面数 小 FOV ${entry.revisits.exp006} / 大 FOV ${entry.revisits.exp007}（yaw、pitch 各差 ≤ ${report.revisit_degrees_per_axis}°）`;
  syncFields();
  showMatchedPose();
}

function filterCases() {
  const group = $("case-group").value;
  populateTasks(Object.keys(cases).filter(id => group === "all" || cases[id].group === group), taskLabel);
  selectTask();
  selectCase();
}

function pickCurrentPose(model) {
  const doc = tracks[model][$("task").value];
  const step = doc.steps[$("step").selectedIndex];
  $("matched-pose").value = `${model}/${step?.observation_index ?? doc.observations.length - 1}`;
  showMatchedPose();
}

function validReview(id, review) {
  if (!Object.hasOwn(cases, id) || !review || typeof review.notes !== "string" ||
      typeof review.reviewed !== "boolean" || !Array.isArray(review.reasons) ||
      !review.reasons.every(reason => Object.hasOwn(reasons, reason)) ||
      new Set(review.reasons).size !== review.reasons.length) return false;
  const target = review.target;
  if (target === null) return !review.reviewed;
  if (!target || target.panorama_sha256 !== tasks[id].panorama.sha256 ||
      !Array.isArray(target.box) || target.box.length !== 4 || !target.box.every(Number.isFinite)) return false;
  const [x, y, w, h] = target.box;
  return x >= 0 && x < 1 && y >= 0 && w > 0 && w <= 1 && h > 0 && y + h <= 1;
}

$("rollout-overview").hidden = true;
$("summary-link").textContent = "下载轨迹统计 JSON";
for (const [key, label] of Object.entries(reasons)) {
  const input = document.createElement("input");
  input.type = "checkbox";
  input.value = key;
  input.onchange = () => storeReview(false);
  const line = element("label");
  line.append(input, document.createTextNode(" " + label));
  $("reason-fields").append(element("p"));
  $("reason-fields").lastChild.append(line);
}
$("case-group").replaceChildren(new Option("全部分歧任务", "all"),
  ...Object.entries(groupNames).filter(([key]) => report.groups[key].tasks)
    .map(([key, label]) => new Option(`${label}（${report.groups[key].tasks}）`, key)));
$("case-group").onchange = filterCases;
$("task").addEventListener("change", selectCase);
for (const [button, direction] of [["previous-case", -1], ["next-case", 1]]) {
  $(button).onclick = () => {
    $("task").selectedIndex += direction;
    $("task").dispatchEvent(new Event("change"));
  };
}
$("matched-pose").onchange = showMatchedPose;
$("pose-small").onclick = () => pickCurrentPose("exp006");
$("pose-large").onclick = () => pickCurrentPose("exp007");
$("case-notes").oninput = () => storeReview(false);
$("clear").addEventListener("click", () => storeReview(false));
$("panorama").addEventListener("pointerup", () => {
  const id = $("task").value;
  const previous = reviews[id] ? reviews[id].target : defaultAnnotations[id];
  if (annotations[id] && annotations[id] !== previous) storeReview(false);
});
$("save-review").onclick = () => {
  const id = $("task").value;
  if (!annotations[id]) {
    $("save-status").textContent = "请先在原始全景中补画可确认的目标框。原因和备注仍保存为草稿。";
    return;
  }
  storeReview(taskStatus(id) !== "已审核");
};
$("export-reviews").onclick = () => {
  const text = JSON.stringify({analysis_id:analysisId, reason_labels:reasons, reviews}, null, 2) + "\n";
  const link = element("a");
  link.href = URL.createObjectURL(new Blob([text], {type:"application/json"}));
  link.download = "hos-case-reviews.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
$("import-reviews").onchange = async event => {
  const input = event.target;
  try {
    const payload = JSON.parse(await input.files[0].text());
    if (payload.analysis_id !== analysisId || !payload.reviews || Array.isArray(payload.reviews) ||
        typeof payload.reviews !== "object" ||
        !Object.entries(payload.reviews).every(([id, review]) => validReview(id, review))) {
      throw new Error("审核文件与当前轨迹或标注格式不匹配");
    }
    reviews = {...reviews, ...payload.reviews};
    applyTargets();
    paintBox();
    syncFields();
    persist();
  } catch (error) {
    $("save-status").textContent = `导入失败 · ${error.message}`;
  } finally {
    input.value = "";
  }
};
applyTargets();
const linkedTask = new URL(location.href).searchParams.get("task");
if (Object.hasOwn(cases, linkedTask)) $("task").value = linkedTask;
filterCases();
refreshProgress();
