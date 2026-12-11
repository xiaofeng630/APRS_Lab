"use strict";

const directions = [
  {label: "FRONT", offset: 0},
  {label: "RIGHT", offset: 90},
  {label: "BACK", offset: 180},
  {label: "LEFT", offset: -90},
];
const wrap = (value, period) => ((value % period) + period) % period;

function canvasContext(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const scale = window.devicePixelRatio || 1;
  const pixelsWide = Math.max(1, Math.round(width * scale));
  const pixelsHigh = Math.max(1, Math.round(height * scale));
  if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
    canvas.width = pixelsWide;
    canvas.height = pixelsHigh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(pixelsWide / width, 0, 0, pixelsHigh / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function drawCompass(canvas, yaw) {
  const surface = canvasContext(canvas);
  if (!surface) return;
  const {ctx, width, height} = surface;
  const radius = Math.min(width, height) / 2 - 17;
  ctx.translate(width / 2, height / 2);
  const point = (angle, distance) => {
    const radians = angle * Math.PI / 180;
    return [distance * Math.sin(radians), -distance * Math.cos(radians)];
  };

  ctx.beginPath();
  ctx.arc(0, 0, radius, 0, 2 * Math.PI);
  ctx.fillStyle = "#0c151a";
  ctx.fill();
  ctx.strokeStyle = "#54717e";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#b5c7d0";
  for (const [angle, text] of [[0, "0°"], [90, "+90°"], [180, "180°"], [-90, "−90°"]]) {
    const distance = radius + (angle === 0 || angle === 180 ? 10 : 14);
    ctx.fillText(text, ...point(angle, distance));
    ctx.beginPath();
    ctx.moveTo(...point(angle, radius - 5));
    ctx.lineTo(...point(angle, radius));
    ctx.stroke();
  }

  for (const {label, offset} of directions) {
    const angle = yaw + offset;
    ctx.strokeStyle = offset === 0 ? "#75f0ce" : "#7b9aa7";
    ctx.lineWidth = offset === 0 ? 2 : 1;
    ctx.beginPath();
    ctx.moveTo(...point(angle, 3));
    ctx.lineTo(...point(angle, radius * 0.54));
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.font = offset === 0 ? "bold 12px system-ui" : "11px system-ui";
    ctx.fillText(label[0], ...point(angle, radius * 0.74));
  }
}

function drawEgoNavigation(canvas, yaw, initialYaw, outline) {
  const surface = canvasContext(canvas);
  if (!surface) return;
  const {ctx, width, height} = surface;
  if (outline) {
    // Draw each edge segment on both sides of an ERP seam without joining across the image.
    ctx.beginPath();
    for (let i = 1; i < outline.length; i++) {
      const [u, v] = outline[i - 1];
      const [nextU, nextV] = outline[i];
      const adjacentU = u + wrap(nextU - u + 0.5, 1) - 0.5;
      for (const period of [-1, 0, 1]) {
        ctx.moveTo((u + period) * width, v * height);
        ctx.lineTo((adjacentU + period) * width, nextV * height);
      }
    }
    ctx.strokeStyle = "#072527";
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = "#75f0ce";
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const {label, offset} of directions) {
    const x = wrap(yaw - initialYaw + offset + 180, 360) / 360 * width;
    const tagWidth = ctx.measureText(label).width + 12;
    const center = Math.max(tagWidth / 2 + 2, Math.min(width - tagWidth / 2 - 2, x));
    const color = offset === 0 ? "#75f0ce" : "#d8eaf0";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.52;
    ctx.setLineDash([3, 6]);
    ctx.beginPath();
    for (const period of [-1, 0, 1]) {
      const guide = x + period * width;
      ctx.moveTo(guide, 21);
      ctx.lineTo(guide, height);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    ctx.fillStyle = "#101a22";
    ctx.fillRect(center - tagWidth / 2, 4, tagWidth, 18);
    ctx.fillStyle = color;
    ctx.fillText(label, center, 13);
  }
}
