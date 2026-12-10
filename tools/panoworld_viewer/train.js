function initTrain(training) {
  const {scenes, stats, fovs} = training;
  const sceneSelect = byId("sample");
  const targetSelect = byId("train-target");
  const category = byId("train-category");
  const size = byId("train-size");
  const quality = byId("train-quality");
  const sequence = byId("train-sequence");
  const startup = byId("startup");
  const percent = value => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
  let filtered = [];
  let sceneIndex = -1;
  let sceneRequest = 0;
  let previewRequest = 0;
  let targets = [];
  let panorama;

  document.title = "PanoWorld · 训练数据浏览";
  document.querySelector(".brand span").textContent = "训练数据浏览";
  byId("stats-link").href = "#train-stats";
  byId("stats-link").textContent = "训练数据统计 ↓";
  byId("prev").textContent = "← 上一图";
  byId("next").textContent = "下一图 →";
  sceneSelect.setAttribute("aria-label", "跳转到全景图");
  byId("views").classList.add("train-erp");
  byId("test-view").hidden = true;
  document.querySelector(".review").hidden = true;
  document.querySelector(".legend").lastChild.textContent = " 当前目标 · 其余框为同图其他目标";
  byId("train-filters").hidden = false;
  byId("train-selection").hidden = false;
  byId("train-views").hidden = false;
  category.add(new Option("全部类别", ""));
  Object.keys(stats.categories).sort().forEach(name => category.add(new Option(name, name)));
  sequence.add(new Option("全部序列", ""));
  Object.entries(stats.sequence_frames).forEach(([id, value]) => {
    sequence.add(new Option(`${id}（${value.frame_count} 帧）`, id));
  });

  function matches([name, extent, eligible, passed, iou, semantic]) {
    const band = extent < 10 ? "small" : extent < 30 ? "medium" : "large";
    const high = passed && iou >= stats.criteria.min_consistency_iou &&
      semantic >= stats.criteria.min_semantic_confidence;
    const matchQuality = {"": true, eligible, high, passed, excluded: !eligible};
    return (!category.value || name === category.value) &&
      (!size.value || band === size.value) && matchQuality[quality.value];
  }

  function drawTargets(selected) {
    if (!panorama) return;
    drawPanorama(panorama);
    const sx = canvas.width / 360;
    const sy = canvas.height / 180;
    for (const i of [...targets.keys()].filter(i => i !== selected).concat(selected)) {
      const target = targets[i];
      if (!target) continue;
      const active = i === selected;
      const [x, y] = target.boundary.center;
      context.beginPath();
      for (const [x1, y1, x2, y2] of target.boundary.segments) {
        context.moveTo(x1 * sx, y1 * sy);
        context.lineTo(x2 * sx, y2 * sy);
      }
      context.strokeStyle = "#101415";
      context.lineWidth = canvas.width / (active ? 300 : 460);
      context.stroke();
      context.strokeStyle = active ? "#ffe171" : "#7be6c7";
      context.lineWidth = canvas.width / (active ? 530 : 820);
      context.stroke();
      const font = Math.round(canvas.width / 80);
      context.font = `bold ${font}px system-ui`;
      context.lineWidth = font / 5;
      context.strokeStyle = "#101415";
      context.fillStyle = active ? "#ffe171" : "#b8ffe9";
      const labelX = Math.min(x * sx + 3, canvas.width - font * 1.6);
      const labelY = Math.max(font, y * sy);
      context.strokeText(i + 1, labelX, labelY);
      context.fillText(i + 1, labelX, labelY);
    }
  }

  function showTarget(i) {
    const request = ++previewRequest;
    const target = targets[i];
    const previewSection = byId("train-views");
    previewSection.hidden = !target;
    drawTargets(i);
    byId("description").textContent = target?.reground_query || (target ? target.category : "本图暂无匹配标注");
    byId("train-captions").hidden = !target;
    byId("train-captions").textContent = [...new Set([target?.caption_brief, target?.caption_dense])]
      .filter(Boolean).join(" · ");
    byId("seam").textContent = target?.boundary.crosses_seam ? "当前 BFOV 跨越 ±180° 接缝" : "";
    if (!target) {
      byId("metadata").replaceChildren();
      return;
    }
    targetSelect.value = i;
    const {target_bfov: bfov, small_view: view} = target;
    const reasons = {
      reground_failed: "重定位未通过", description_incomplete: "描述未通过检查",
      mask_unverified: "掩码未通过验证", visibility_below_80: "可见率低于 80%",
      quality_below_threshold: "低于质量阈值",
    };
    entries(byId("metadata"), [
      ["目标", target.target_id], ["类别", target.category],
      ["BFOV", bfov.slice(2).map(degrees).join(" × ")],
      ["yaw / pitch", bfov.slice(0, 2).map(degrees).join(" / ")],
      ["ERP BBox（像素）", target.bbox_xyxy?.join(", ") ?? "—"],
      ["重定位", target.reground_passed === true ? "通过" : target.reground_passed === false ? "未通过" : "未校验"],
      ["一致性 IoU", percent(target.consistency_iou)], ["语义置信度", percent(target.semantic_confidence)],
      ["实机可见率", percent(view?.fraction)],
      ["筛选", target.eligible ? "入选" : target.exclusion_reasons.map(reason => reasons[reason]).join(" · ")],
    ]);
    byId("train-camera-info").textContent = `${fovs.camera.map(degrees).join(" × ")} · ${percent(view?.fraction)}`;
    for (const mode of ["camera", "hos"]) {
      const old = byId(`train-${mode}`);
      const status = byId(`train-${mode}-status`);
      old.hidden = true;
      status.textContent = "正在渲染…";
      const image = new Image();
      image.onload = () => {
        if (request !== previewRequest) return;
        image.id = old.id;
        image.alt = old.alt;
        old.replaceWith(image);
        status.textContent = "";
      };
      image.onerror = () => {
        if (request === previewRequest) status.textContent = "透视图渲染失败。";
      };
      image.src = `/api/train/${sceneIndex}/${i}/${mode}`;
    }
  }

  async function showScene(i) {
    const request = ++sceneRequest;
    ++previewRequest;
    sceneIndex = i;
    const scene = scenes[i];
    const position = filtered.indexOf(i);
    sceneSelect.value = i;
    byId("prev").disabled = position <= 0;
    byId("next").disabled = position >= filtered.length - 1;
    byId("progress").textContent = `第 ${position + 1} / ${filtered.length} 图 · 全批 ${scenes.length} 图`;
    byId("source-path").textContent = [scene.image_path, scene.scene_id, scene.sequence_id,
      scene.frame_number == null ? "" : `帧 ${scene.frame_number}`].filter(Boolean).join(" · ");
    panorama = null;
    targets = [];
    const image = new Image();
    canvas.hidden = true;
    byId("erp-info").textContent = "";
    byId("erp-status").textContent = "正在加载全景…";
    byId("train-matches").textContent = "";
    targetSelect.replaceChildren();
    targetSelect.disabled = true;
    showTarget(-1);
    image.onload = () => {
      if (request !== sceneRequest) return;
      panorama = image;
      drawTargets(Number(targetSelect.value || -1));
      canvas.hidden = false;
      byId("erp-status").textContent = "";
      byId("erp-info").textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
    };
    image.onerror = () => {
      if (request === sceneRequest) byId("erp-status").textContent = "全景图读取失败。";
    };
    image.src = `/api/train/${i}/erp`;
    try {
      const response = await fetch(`/api/train/${i}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const result = await response.json();
      if (request !== sceneRequest) return;
      targets = result;
      const matching = [];
      targets.forEach((target, j) => {
        const match = matches(scene.filters[j]);
        if (match) matching.push(j);
        targetSelect.add(new Option(`${j + 1}. ${target.category} · ${target.target_id}${match ? "" : "（筛选外）"}`, j));
      });
      targetSelect.disabled = !targets.length;
      byId("train-matches").textContent = `${matching.length} 个符合筛选 · 本图 ${targets.length} 个目标`;
      showTarget(matching[0] ?? (targets.length ? 0 : -1));
    } catch (error) {
      if (request === sceneRequest) byId("train-matches").textContent = `目标读取失败（${error.message}）`;
    }
  }

  function applyFilters() {
    const targetsFiltered = Boolean(category.value || size.value || quality.value);
    filtered = scenes.flatMap((scene, i) => {
      const keep = (!sequence.value || scene.sequence_id === sequence.value) &&
        (!targetsFiltered || scene.filters.some(matches));
      return keep ? [i] : [];
    });
    sceneSelect.replaceChildren(...filtered.map(i => {
      const scene = scenes[i];
      return new Option(`${scene.release_id} · ${scene.original_stem}`, i);
    }));
    byId("viewer").classList.toggle("train-empty", !filtered.length);
    startup.hidden = Boolean(filtered.length);
    startup.textContent = "没有符合筛选条件的全景图。";
    if (filtered.length) showScene(filtered.includes(sceneIndex) ? sceneIndex : filtered[0]);
    else {
      ++sceneRequest;
      ++previewRequest;
    }
  }

  for (const filter of [category, size, quality, sequence]) filter.onchange = applyFilters;
  sceneSelect.onchange = () => showScene(Number(sceneSelect.value));
  targetSelect.onchange = () => showTarget(Number(targetSelect.value));
  byId("prev").onclick = () => showScene(filtered[filtered.indexOf(sceneIndex) - 1]);
  byId("next").onclick = () => showScene(filtered[filtered.indexOf(sceneIndex) + 1]);
  canvas.onclick = event => {
    if (!targets.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * 360 / rect.width;
    const y = (event.clientY - rect.top) * 180 / rect.height;
    let nearest = -1;
    let distance = Infinity;
    targets.forEach((target, i) => {
      const [cx, cy] = target.boundary.center;
      const [,, width, height] = target.target_bfov;
      const dx = Math.abs((x - cx + 540) % 360 - 180);
      const dy = Math.abs(y - cy);
      if (dx <= Math.max(2, width / 2) && dy <= Math.max(2, height / 2) && Math.hypot(dx, dy) < distance) {
        nearest = i;
        distance = Math.hypot(dx, dy);
      }
    });
    if (nearest >= 0) showTarget(nearest);
  };

  const totals = stats.counts;
  entries(byId("train-totals"), [
    ["本地全景", count(totals.panoramas)], ["匹配标注的全景", count(totals.matched_panoramas)],
    ["入选目标", count(totals.eligible_targets ?? 0)],
  ]);
  entries(byId("train-coverage"), [
    ["分辨率", Object.keys(stats.resolutions).join(" / ")],
    ["目标", count(totals.targets)], ["平均目标 / 匹配全景", stats.mean_targets_per_matched_panorama.toFixed(2)],
    ["采集序列", count(totals.sequences)], ["重定位通过率", percent(stats.reground_pass_rate)],
    ["小 FOV 可见率 ≥80%", count(totals.visibility_at_least_80)],
  ]);
  const {width, height} = stats.bfov_deg;
  if (width.quantiles) entries(byId("train-quantiles"), Object.entries(width.quantiles).map(
    ([key, value]) => [key, `${degrees(value)} × ${degrees(height.quantiles[key])}`]));
  entries(byId("train-categories"), Object.entries(stats.categories).slice(0, 10));
  entries(byId("train-sequences"), Object.entries(stats.sequence_frames).map(([id, value]) => [
    id, `${value.frame_count} 帧 · ${value.matched_frames} 帧有标注`,
  ]));
  byId("train-stats").hidden = false;
  byId("viewer").hidden = false;
  applyFilters();
}
