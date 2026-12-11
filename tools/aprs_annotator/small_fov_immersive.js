import {PanoramaSphere} from "/panorama-sphere.js";

const element = id => document.getElementById(id);
const signed = value => (value > 0 ? "+" : "") + value + "°";
const angles = pose => `Yaw ${pose.yaw_deg.toFixed(2)}° · Pitch ${pose.pitch_deg.toFixed(2)}°`;
const wrap = yaw => ((yaw + 180) % 360 + 360) % 360 - 180;

function dragView(surface, start, update, finish) {
  let drag;
  surface.addEventListener("pointerdown", event => {
    if (drag || event.button !== 0) return;
    const pose = start();
    if (!pose) return;
    const {width, height} = surface.getBoundingClientRect();
    drag = {x: event.clientX, y: event.clientY, width, height, pose, pointer: event.pointerId};
    surface.setPointerCapture(event.pointerId);
    surface.classList.add("dragging");
  });
  function move(event) {
    const x = event.clientX - drag.x;
    const y = event.clientY - drag.y;
    return {pose: {yaw_deg: wrap(drag.pose.yaw_deg - 180 * x / drag.width),
      pitch_deg: Math.max(-90, Math.min(90, drag.pose.pitch_deg + 135 * y / drag.height))},
      distance: Math.hypot(x, y)};
  }
  surface.addEventListener("pointermove", event => {
    if (drag?.pointer === event.pointerId) update(move(event).pose);
  });
  function end(event, canceled) {
    if (drag?.pointer !== event.pointerId) return;
    const {pose, distance} = move(event);
    drag = null;
    surface.classList.remove("dragging");
    finish(canceled || distance < 3 ? null : pose);
  }
  surface.addEventListener("pointerup", event => end(event, false));
  surface.addEventListener("pointercancel", event => end(event, true));
  surface.addEventListener("lostpointercapture", event => end(event, true));
}

async function loadPicture(path, revision, step) {
  const query = new URLSearchParams({rev: revision});
  if (step !== undefined) query.set("step", step);
  const image = new Image();
  image.src = `${path}?${query}`;
  await image.decode();
  return image;
}

export class ImmersiveAnnotator {
  constructor({preview, commit, toggleFree, canMove, showError, viewChanged}) {
    this.preview = preview;
    this.commit = commit;
    this.toggleFree = toggleFree;
    this.canMove = canMove;
    this.showError = showError;
    this.viewChanged = viewChanged;
    this.sphereVisible = false;
    this.candidateVersion = 0;
    this.memoryVersion = 0;
    this.freeVersion = 0;
    this.freeReady = false;
    this.aim = element("vr-aim");

    document.body.classList.add("immersive");
    document.title = "APRS 小 FOV 沉浸式标注";
    document.querySelector("h1").textContent = "APRS 小 FOV 沉浸式标注";
    element("switch-surface").textContent = "返回二维标注";
    element("switch-surface").href = "/";
    element("vr-controls").hidden = false;
    element("vr-memory-toggle").hidden = false;
    element("assistance").hidden = true;
    element("ego-hint").textContent = "点击选择候选视角";

    element("vr-confirm").onclick = () => {
      if (this.canMove() && this.pending) this.commit(this.pending);
    };
    element("vr-cancel").onclick = () => this.cancel();
    element("vr-free").onclick = () => {
      if (!this.active.free_browse) {
        try {
          this.freeSphere ??= new PanoramaSphere(element("vr-panorama-canvas"), this.spec);
        } catch {
          this.showError("浏览器的 WebGL 2 不可用，仍可用已确认画面完成标注。");
          return;
        }
      }
      this.toggleFree(!this.active.free_browse);
    };
    element("vr-memory-toggle").onclick = () => this.switchMemory();
    dragView(element("vr-main"), () => {
      if (this.active?.free_browse) return this.freeReady ? this.freeSphere.pose : null;
      if (!this.canMove()) return null;
      this.cancel();
      return this.active.pose;
    }, pose => this.dragCamera(pose), pose => this.releaseCamera(pose));
    dragView(element("vr-memory"), () => this.memoryReady ? this.memorySphere.pose : null,
      pose => this.memorySphere.look(pose), () => {});
  }

  setState(active, spec, revision) {
    const retainedFree = this.active?.id === active.id && this.active.free_browse && active.free_browse;
    this.active = active;
    this.spec = spec;
    this.revision = revision;
    this.cancel();

    element("rgb-heading").textContent = active.free_browse ? "自由全景浏览" : "固定相机视图";
    element("vr-free").textContent = active.free_browse ? "返回正式标注" : "自由浏览（记为 assisted）";
    element("vr-instruction").textContent = active.free_browse
      ? "拖动浏览完整场景。浏览不增加轨迹步数。"
      : "拖动瞄准，松开后确认旋转。确认前保持当前画面。";
    if (active.free_browse) {
      if (!retainedFree || !this.freeReady) this.loadFreePanorama();
      return;
    }
    this.freeVersion++;
    this.freeReady = false;
    element("vr-panorama-canvas").hidden = true;
    this.freeSphere?.setImage(null);
  }

  setControls(busy, reviewing) {
    element("vr-free").disabled = busy || reviewing || !this.active;
    element("vr-memory-toggle").disabled = busy || !this.active;
    element("vr-confirm").disabled = !this.pending || !this.canMove();
    element("vr-cancel").disabled = !this.pending && this.aim.hidden;
  }

  setFrame(index) {
    if (this.index !== index && !this.active.free_browse) this.cancel();
    this.index = index;
    if (this.sphereVisible) this.loadMemory();
  }

  dragCamera(pose) {
    if (this.active.free_browse && this.freeReady) {
      this.freeSphere.look(pose);
      this.showAim(`自由浏览 · ${angles(pose)}`);
      this.viewChanged();
    } else if (this.canMove()) {
      this.showAim(`拖动朝向 · ${angles(pose)}`);
    }
  }

  releaseCamera(pose) {
    if (this.active.free_browse || !this.canMove()) return;
    if (!pose) {
      this.cancel();
      return;
    }
    const origin = this.active.timeline[0].pose.yaw_deg;
    this.select({u: (wrap(pose.yaw_deg - origin) + 180) / 360, v: (90 - pose.pitch_deg) / 180});
  }

  showAim(text) {
    this.aim.textContent = text;
    this.aim.hidden = false;
  }

  cancel() {
    this.candidateVersion++;
    this.pending = null;
    this.aim.hidden = true;
    element("vr-confirm").disabled = true;
    element("vr-cancel").disabled = true;
  }

  async select(params) {
    this.cancel();
    const version = this.candidateVersion;
    this.showAim("正在吸附到可用姿态…");
    element("vr-cancel").disabled = false;
    try {
      const {pose, action} = await this.preview(params);
      if (version !== this.candidateVersion || !this.canMove()) return;
      const {delta_theta: yaw, delta_phi: pitch} = action;
      if (!yaw && !pitch) {
        this.showAim("已吸附到当前姿态，请拖得更远。");
        return;
      }
      this.pending = params;
      this.showAim(`候选 ${angles(pose)} · 旋转 ${signed(yaw)} / ${signed(pitch)}`);
      element("vr-confirm").disabled = false;
    } catch (error) {
      if (version === this.candidateVersion) {
        this.cancel();
        this.showError(error.message);
      }
    }
  }

  async loadFreePanorama() {
    const version = ++this.freeVersion;
    const canvas = element("vr-panorama-canvas");
    this.freeReady = false;
    canvas.hidden = true;
    try {
      this.freeSphere ??= new PanoramaSphere(canvas, this.spec);
      const image = await loadPicture("/view/source_panorama", this.revision);
      if (version !== this.freeVersion) return;
      canvas.hidden = false;
      this.freeSphere.setImage(image);
      this.freeSphere.look(this.active.pose);
      this.freeReady = true;
      this.showAim(`自由浏览 · ${angles(this.active.pose)}`);
      this.viewChanged();
    } catch {
      if (version === this.freeVersion) this.showError("完整全景加载失败，退出自由浏览后可以继续标注。");
    }
  }

  switchMemory() {
    if (!this.sphereVisible) {
      try {
        this.memorySphere ??= new PanoramaSphere(element("vr-memory-canvas"), this.spec);
      } catch {
        this.showError("浏览器的 WebGL 2 不可用，可以继续查看 2D EgoSphere。");
        return;
      }
    }
    this.sphereVisible = !this.sphereVisible;
    element("ego-2d").hidden = this.sphereVisible;
    element("vr-memory").hidden = !this.sphereVisible;
    element("ego-hint").hidden = this.sphereVisible;
    element("vr-memory-toggle").textContent = this.sphereVisible ? "切换 2D" : "切换 3D";
    element("vr-memory-toggle").setAttribute("aria-pressed", String(this.sphereVisible));
    if (this.sphereVisible) this.loadMemory();
    else this.memoryVersion++;
  }

  async loadMemory() {
    const version = ++this.memoryVersion;
    const {active, index} = this;
    const caption = element("vr-memory-status");
    this.memoryReady = false;
    this.memorySphere.setImage(null);
    this.memorySphere.setVisits([], 0);
    caption.textContent = "正在加载历史记忆…";
    try {
      const image = await loadPicture("/view/egosphere_raw", this.revision, index);
      if (version !== this.memoryVersion) return;
      const initial = active.timeline[0].pose.yaw_deg;
      const pose = active.timeline[index].pose;
      this.memorySphere.setVisits(active.timeline.slice(0, index + 1).map(frame => frame.pose), initial);
      this.memorySphere.setImage(image);
      this.memorySphere.look({...pose, yaw_deg: wrap(pose.yaw_deg - initial)});
      this.memoryReady = true;
      caption.textContent = "拖动查看历史记忆";
    } catch {
      if (version === this.memoryVersion) caption.textContent = "记忆加载失败，可切回 2D";
    }
  }
}
