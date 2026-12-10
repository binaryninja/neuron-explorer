/**
 * Vendored Three.js 0.169.0 spectral landscape renderer with automatic 2D Canvas fallback.
 */
import * as THREE from "three";

const _renderers = new WeakMap();

function getRenderer(canvas) {
  let renderer = _renderers.get(canvas);
  if (!renderer) {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    _renderers.set(canvas, renderer);
  }
  return renderer;
}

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
    const renderer = getRenderer(canvas);
    const width = canvas.clientWidth || canvas.width || 760;
    const height = canvas.clientHeight || canvas.height || 240;
    const dpr = Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x0b1016, 1);

    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0x0b1016, 22, 46);
    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 200);
    camera.position.set(3.8, 7.6, 17.5);
    camera.lookAt(0, 2.2, 0);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(8, 15, 12);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x7fb4ff, 0.45);
    fillLight.position.set(-10, 8, -6);
    scene.add(fillLight);
    scene.add(new THREE.AmbientLight(0x88aacc, 0.5));

    const grid = new THREE.GridHelper(22, 22, 0x263547, 0x18222e);
    grid.position.y = 0;
    scene.add(grid);

    const count = Math.max(1, values.length);
    const span = Math.min(18, Math.max(8, count * 1.1));
    const barW = Math.min(0.85, Math.max(0.22, (span / count) * 0.64));
    const geom = new THREE.BoxGeometry(barW, 1, barW);
    const materials = [];
    for (let i = 0; i < values.length; i += 1) {
      const norm = values[i] / maxVal;
      const h = Math.max(0.18, norm * 6.4);
      const isSpike = norm > 0.7;
      const mat = new THREE.MeshStandardMaterial({
        color: isSpike ? 0xed91b1 : 0x80dfc5,
        emissive: isSpike ? 0x5c1832 : 0x10382e,
        emissiveIntensity: isSpike ? 0.55 : 0.35,
        roughness: 0.32,
        metalness: 0.12,
      });
      materials.push(mat);
      const mesh = new THREE.Mesh(geom, mat);
      mesh.scale.set(1, h, 1);
      mesh.position.set(-span / 2 + ((i + 0.5) / count) * span, h / 2, 0);
      scene.add(mesh);
    }
    renderer.render(scene, camera);
    geom.dispose();
    for (const mat of materials) mat.dispose();
    if (grid.geometry) grid.geometry.dispose();
    if (Array.isArray(grid.material)) grid.material.forEach((m) => m.dispose());
    else if (grid.material) grid.material.dispose();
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
