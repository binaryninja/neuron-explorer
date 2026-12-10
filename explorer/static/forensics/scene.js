/**
 * Vendored Three.js 0.169.0 spectral landscape renderer with automatic 2D Canvas fallback.
 */
import * as THREE from "three";

export function renderSpectralLandscape(canvas, rows) {
  if (!canvas) return;
  const items = Array.isArray(rows) ? rows.slice(0, 64) : [];
  const metricFor = (row) => {
    for (const k of ["sigma1", "top_singular_value", "effective_rank", "frobenius_norm", "rms_ulp"]) {
      const v = Number(row && row[k]);
      if (Number.isFinite(v)) return Math.abs(v);
    }
    return 0;
  };
  const values = items.map(metricFor);
  const maxVal = Math.max(1e-9, ...values);

  // Try vendored Three.js WebGL landscape; gracefully fall back to 2D Canvas in headless/software environments.
  try {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    const width = canvas.clientWidth || canvas.width || 760;
    const height = canvas.clientHeight || canvas.height || 240;
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x0c1117, 1);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200);
    camera.position.set(0, 9, 18);
    camera.lookAt(0, 2, 0);

    const light = new THREE.DirectionalLight(0xffffff, 1.2);
    light.position.set(6, 14, 10);
    scene.add(light);
    scene.add(new THREE.AmbientLight(0x88aacc, 0.55));

    const count = Math.max(1, values.length);
    const span = 18;
    const barW = Math.min(0.45, (span / count) * 0.72);
    const geom = new THREE.BoxGeometry(barW, 1, barW);
    for (let i = 0; i < values.length; i += 1) {
      const norm = values[i] / maxVal;
      const h = Math.max(0.15, norm * 6.5);
      const color = norm > 0.7 ? 0xed91b1 : 0x80dfc5;
      const mat = new THREE.MeshStandardMaterial({ color });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.scale.set(1, h, 1);
      mesh.position.set(-span / 2 + ((i + 0.5) / count) * span, h / 2, 0);
      scene.add(mesh);
    }
    renderer.render(scene, camera);
    renderer.dispose();
    return;
  } catch {
    // Fallback to crisp 2D Canvas bar chart below.
  }

  const ctx = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
  if (!ctx) return;
  const w = canvas.width || 760;
  const h = canvas.height || 240;
  ctx.fillStyle = "#0c1117";
  ctx.fillRect(0, 0, w, h);
  if (!values.length) {
    ctx.fillStyle = "#94a1ae";
    ctx.font = "13px monospace";
    ctx.fillText("No spectral_summary rows available for this session.", 20, h / 2);
    return;
  }
  const pad = 24;
  const barSlot = (w - pad * 2) / values.length;
  for (let i = 0; i < values.length; i += 1) {
    const norm = values[i] / maxVal;
    const bh = Math.max(2, norm * (h - pad * 2));
    ctx.fillStyle = norm > 0.7 ? "#ed91b1" : "#80dfc5";
    ctx.fillRect(pad + i * barSlot + 1, h - pad - bh, Math.max(2, barSlot - 2), bh);
  }
}
