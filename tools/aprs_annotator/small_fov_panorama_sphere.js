import * as THREE from "/vendor/three/three.module.min.js";

const radians = (degrees) => degrees * Math.PI / 180;

export function orientCamera(camera, pose, cameraSpec) {
  const {near, far} = camera;
  const halfWidth = near * Math.tan(radians(cameraSpec.hfov_deg / 2));
  const halfHeight = near * Math.tan(radians(cameraSpec.vfov_deg / 2));
  // The backend uses two independent half-angles even when the display is 16:9.
  camera.projectionMatrix.makePerspective(-halfWidth, halfWidth, halfHeight, -halfHeight, near, far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.rotation.set(radians(pose.pitch_deg), -radians(pose.yaw_deg), 0, "YXZ");
  camera.updateMatrixWorld();
}

export class PanoramaSphere {
  constructor(canvas, cameraSpec) {
    this.spec = cameraSpec;
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true});
    this.renderer.setClearColor(0x000000);
    this.camera = new THREE.PerspectiveCamera(cameraSpec.vfov_deg, 16 / 9, 0.02, 2);
    this.scene = new THREE.Scene();
    this.pose = {yaw_deg: 0, pitch_deg: 0};
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.sphere = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {imageMap: {value: null}},
      vertexShader: `
        varying vec3 direction;
        void main() {
          direction = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 direction;
        uniform sampler2D imageMap;
        void main() {
          vec3 ray = normalize(direction);
          // APRS is +yaw to the right, +pitch up, with yaw 0 at the ERP center.
          float horizontal = length(ray.xz);
          float yaw = horizontal > 1e-7 ? atan(ray.x, -ray.z) : 0.0;
          float pitch = atan(ray.y, horizontal);
          vec2 uv = vec2(yaw / 6.28318530718 + 0.5, pitch / 3.14159265359 + 0.5);
          gl_FragColor = vec4(texture2D(imageMap, uv).rgb, 1.0);
        }
      `,
    }));
    this.sphere.visible = false;
    this.scene.add(this.sphere);
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(canvas);
  }

  setImage(image) {
    this.sphere.material.uniforms.imageMap.value?.dispose();
    let texture = null;
    if (image) {
      texture = new THREE.Texture(image);
      texture.wrapS = THREE.RepeatWrapping;
      texture.minFilter = THREE.LinearFilter;
      texture.generateMipmaps = false;
      texture.needsUpdate = true;
    }
    this.sphere.material.uniforms.imageMap.value = texture;
    this.sphere.visible = !!image;
    this.draw();
  }

  look(pose) {
    this.pose = pose;
    this.draw();
  }

  setVisits(poses, initialYaw) {
    for (const marker of [...this.markers.children]) {
      this.markers.remove(marker);
      marker.material.map.dispose();
      marker.material.dispose();
    }
    const visits = new Map();
    for (const [index, pose] of poses.entries()) {
      const yaw = ((pose.yaw_deg - initialYaw + 180) % 360 + 360) % 360 - 180;
      const pitch = pose.pitch_deg;
      const key = `${Math.round(yaw * 10000)}:${Math.round(pitch * 10000)}`;
      if (!visits.has(key)) visits.set(key, {yaw, pitch, numbers: []});
      visits.get(key).numbers.push(index + 1);
    }
    for (const {yaw, pitch, numbers} of visits.values()) {
      const label = document.createElement("canvas");
      const ctx = label.getContext("2d");
      const lines = [];
      for (let i = 0; i < numbers.length; i += 6) lines.push(numbers.slice(i, i + 6).join(","));
      const font = "bold 23px system-ui";
      ctx.font = font;
      label.width = Math.ceil(Math.max(...lines.map(line => ctx.measureText(line).width))) + 14;
      label.height = 26 * lines.length + 6;
      ctx.font = font;
      ctx.fillStyle = "#10262b";
      ctx.fillRect(0, 0, label.width, label.height);
      ctx.strokeStyle = "#75f0ce";
      ctx.strokeRect(0.5, 0.5, label.width - 1, label.height - 1);
      ctx.fillStyle = "#e7fff7";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      lines.forEach((line, index) => ctx.fillText(line, label.width / 2, 16 + 26 * index));
      const texture = new THREE.CanvasTexture(label);
      texture.colorSpace = THREE.SRGBColorSpace;
      const marker = new THREE.Sprite(new THREE.SpriteMaterial({map: texture, transparent: true}));
      const p = radians(Math.min(89, pitch + 3));
      const y = radians(yaw);
      marker.position.set(Math.cos(p) * Math.sin(y), Math.sin(p), -Math.cos(p) * Math.cos(y))
        .multiplyScalar(0.93);
      marker.scale.set(label.width / 520, label.height / 520, 1);
      this.markers.add(marker);
    }
  }

  draw() {
    const {width, height} = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    if (this.renderer.getPixelRatio() !== pixelRatio) this.renderer.setPixelRatio(pixelRatio);
    if (this.canvas.width !== Math.floor(width * pixelRatio)
        || this.canvas.height !== Math.floor(height * pixelRatio)) this.renderer.setSize(width, height, false);
    orientCamera(this.camera, this.pose, this.spec);
    this.renderer.render(this.scene, this.camera);
  }
}
