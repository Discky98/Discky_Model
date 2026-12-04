/**
 * Shared pointer coordinates and subtle spider-web / neural mesh background canvas.
 */
window.DisckyPointer = {
  x: window.innerWidth / 2,
  y: window.innerHeight / 2,
};

window.addEventListener('mousemove', (e) => {
  window.DisckyPointer.x = e.clientX;
  window.DisckyPointer.y = e.clientY;
});

window.addEventListener(
  'touchmove',
  (e) => {
    if (e.touches && e.touches[0]) {
      window.DisckyPointer.x = e.touches[0].clientX;
      window.DisckyPointer.y = e.touches[0].clientY;
    }
  },
  { passive: true }
);

(function initTechWebModule() {
  const webCanvas = document.getElementById('techWebCanvas');
  const webCtx = webCanvas ? webCanvas.getContext('2d') : null;
  let webNodes = [];
  let webWidth = 0;
  let webHeight = 0;

  function initTechWeb() {
    if (!webCanvas || !webCtx) return;
    const parent = webCanvas.parentElement;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    webWidth = parent.clientWidth;
    webHeight = parent.clientHeight;
    webCanvas.width = webWidth * dpr;
    webCanvas.height = webHeight * dpr;
    webCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    webNodes = [];
    const cx = webWidth * 0.5;
    const cy = webHeight * 0.34;
    const rings = 5;
    const spokes = 14;
    const maxRadius = Math.max(webWidth, webHeight) * 0.62;

    for (let r = 1; r <= rings; r++) {
      const radius = (maxRadius / rings) * r;
      for (let s = 0; s < spokes; s++) {
        const angle = (Math.PI * 2 * s) / spokes + (r % 2 === 0 ? 0.12 : 0);
        const jitterX = (Math.random() - 0.5) * 28;
        const jitterY = (Math.random() - 0.5) * 28;
        const baseX = cx + Math.cos(angle) * radius + jitterX;
        const baseY = cy + Math.sin(angle) * radius + jitterY;
        webNodes.push({
          baseX,
          baseY,
          x: baseX,
          y: baseY,
          phase: Math.random() * Math.PI * 2,
          speed: 0.004 + Math.random() * 0.004,
        });
      }
    }
  }

  function renderTechWeb() {
    if (!webCanvas || !webCtx) return;
    webCtx.clearRect(0, 0, webWidth, webHeight);

    const rect = webCanvas.getBoundingClientRect();
    const localMouseX = window.DisckyPointer.x - rect.left;
    const localMouseY = window.DisckyPointer.y - rect.top;
    const cx = webWidth * 0.5;
    const cy = webHeight * 0.34;

    for (let r = 1; r <= 5; r++) {
      const radius = ((Math.max(webWidth, webHeight) * 0.62) / 5) * r;
      webCtx.beginPath();
      webCtx.arc(cx, cy, radius, 0, Math.PI * 2);
      webCtx.strokeStyle = `rgba(210, 215, 225, ${0.026 - r * 0.003})`;
      webCtx.lineWidth = 0.75;
      webCtx.stroke();
    }

    for (let i = 0; i < webNodes.length; i++) {
      const n = webNodes[i];
      n.phase += n.speed;
      const driftX = Math.cos(n.phase) * 4;
      const driftY = Math.sin(n.phase) * 4;

      const dx = localMouseX - (n.baseX + driftX);
      const dy = localMouseY - (n.baseY + driftY);
      const dist = Math.hypot(dx, dy);
      const influenceRadius = 190;

      let pullX = 0;
      let pullY = 0;
      if (dist < influenceRadius && dist > 1) {
        const force = (1 - dist / influenceRadius) * 14;
        pullX = (dx / dist) * force;
        pullY = (dy / dist) * force;
      }

      n.x += (n.baseX + driftX + pullX - n.x) * 0.08;
      n.y += (n.baseY + driftY + pullY - n.y) * 0.08;
    }

    for (let i = 0; i < webNodes.length; i++) {
      const a = webNodes[i];

      for (let j = i + 1; j < webNodes.length; j++) {
        const b = webNodes[j];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        const maxLink = 155;
        if (dist < maxLink) {
          const alpha = (1 - dist / maxLink) * 0.055;
          webCtx.beginPath();
          webCtx.moveTo(a.x, a.y);
          webCtx.lineTo(b.x, b.y);
          webCtx.strokeStyle = `rgba(220, 225, 235, ${alpha.toFixed(4)})`;
          webCtx.lineWidth = 0.7;
          webCtx.stroke();
        }
      }

      const mouseDist = Math.hypot(a.x - localMouseX, a.y - localMouseY);
      if (mouseDist < 175) {
        const cursorAlpha = (1 - mouseDist / 175) * 0.11;
        webCtx.beginPath();
        webCtx.moveTo(a.x, a.y);
        webCtx.lineTo(localMouseX, localMouseY);
        webCtx.strokeStyle = `rgba(255, 255, 255, ${cursorAlpha.toFixed(4)})`;
        webCtx.lineWidth = 0.75;
        webCtx.stroke();
      }

      const highlight = mouseDist < 175 ? (1 - mouseDist / 175) * 0.22 : 0;
      webCtx.beginPath();
      webCtx.arc(a.x, a.y, 1.35, 0, Math.PI * 2);
      webCtx.fillStyle = `rgba(225, 230, 240, ${(0.09 + highlight).toFixed(3)})`;
      webCtx.fill();
    }

    requestAnimationFrame(renderTechWeb);
  }

  window.addEventListener('resize', initTechWeb);
  initTechWeb();
  requestAnimationFrame(renderTechWeb);
})();
