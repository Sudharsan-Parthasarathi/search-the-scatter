/**
 * ZERO-TEXT: 2D VISUAL STAR MAP EXPLORER (v2.5 Radiant Spotlight & Centering)
 * Interactive high-DPI HTML5 canvas displaying UMAP 2D coordinates,
 * cluster groups, density centroids, and pan-zoom navigation.
 */

class Galaxy2D {
  constructor(canvasId, options = {}) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.container = this.canvas.parentElement;
    this.options = Object.assign({
      onSelect: null,
      onHover: null,
    }, options);

    this.items = [];
    this.selectedItem = null;
    this.hoveredItem = null;

    // View transform
    this.offsetX = 0;
    this.offsetY = 0;
    this.scale = 1.0;
    this.isDragging = false;
    this.mouseDownX = 0;
    this.mouseDownY = 0;
    this.lastX = 0;
    this.lastY = 0;

    this.points = [];
    this.imageCache = new Map();
    this.bgStars = Array.from({ length: 75 }, () => ({
      rx: Math.random(),
      ry: Math.random(),
      r: 0.6 + Math.random() * 1.4,
      a: 0.12 + Math.random() * 0.28,
    }));
    this.init();
  }

  init() {
    this.resize();
    window.addEventListener('resize', () => this.resize());
    this.bindEvents();
    this.render();
  }

  resize() {
    this.width = Math.max(1, this.container.clientWidth || window.innerWidth || 1000);
    this.height = Math.max(1, this.container.clientHeight || window.innerHeight || 700);
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = this.width * dpr;
    this.canvas.height = this.height * dpr;
    this.canvas.style.width = this.width + 'px';
    this.canvas.style.height = this.height + 'px';
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setItems(items) {
    this.items = items || [];
    if (this.selectedItem) {
      const still = this.items.find(it => it.filename === this.selectedItem.filename);
      if (!still) this.selectedItem = null;
    }
    this.fitView();
    this.render();
  }

  fitView() {
    if (!this.items.length) {
      this.offsetX = (this.width || window.innerWidth) / 2;
      this.offsetY = (this.height || window.innerHeight) / 2;
      this.scale = 1.0;
      return;
    }

    const xs = this.items.map(it => it.x ?? it.x3d ?? 0);
    const ys = this.items.map(it => it.y ?? it.y3d ?? 0);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);

    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    const w = this.width > 100 ? this.width : (window.innerWidth || 1000);
    const h = this.height > 100 ? this.height : (window.innerHeight || 800);
    const marginX = Math.max(120, w * 0.16);
    const marginY = Math.max(100, h * 0.16);
    const scaleX = Math.max(8, (w - marginX * 2) / spanX);
    const scaleY = Math.max(8, (h - marginY * 2) / spanY);
    this.scale = Math.min(scaleX, scaleY, 220);

    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    this.offsetX = w / 2 - midX * this.scale;
    this.offsetY = h / 2 + midY * this.scale;
  }

  focusItem(item) {
    if (!item) return;
    const target = this.points.find(p => p.filename === item.filename);
    if (!target) return;

    // Smooth center on target
    const targetOffsetX = this.width / 2 - (item.x ?? 0) * this.scale;
    const targetOffsetY = this.height / 2 + (item.y ?? 0) * this.scale;
    this.offsetX = targetOffsetX;
    this.offsetY = targetOffsetY;
    this.render();
  }

  zoomIn() {
    this.scale *= 1.25;
    this.render();
  }

  zoomOut() {
    this.scale = Math.max(5, this.scale / 1.25);
    this.render();
  }

  getThumbnail(filename) {
    if (!filename) return null;
    if (this.imageCache.has(filename)) {
      const entry = this.imageCache.get(filename);
      return entry.loaded ? entry.img : null;
    }
    const img = new Image();
    const entry = { img, loaded: false };
    this.imageCache.set(filename, entry);
    img.onload = () => {
      entry.loaded = true;
      this.render();
    };
    const relPath = `/api/image/${encodeURIComponent(filename)}`;
    img.src = typeof window.zeroTextApiUrl === 'function' ? window.zeroTextApiUrl(relPath) : relPath;
    return null;
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;

    ctx.clearRect(0, 0, w, h);

    // Subtle ambient starfield dust
    this.bgStars.forEach(s => {
      ctx.fillStyle = `rgba(180, 220, 255, ${s.a})`;
      ctx.beginPath();
      ctx.arc(s.rx * w, s.ry * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    });

    // Subtle background grid
    ctx.strokeStyle = 'rgba(112, 225, 209, 0.035)';
    ctx.lineWidth = 1;
    const gridSize = 48;
    for (let x = (this.offsetX % gridSize); x < w; x += gridSize) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = (this.offsetY % gridSize); y < h; y += gridSize) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    if (!this.items.length) {
      ctx.fillStyle = '#5a6b85';
      ctx.font = '14px Segoe UI, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('No images in view', w / 2, h / 2);
      return;
    }

    this.points = [];
    const clusters = {};
    const hasMatches = this.items.some(it => (it.final || 0) > 0.2);

    this.items.forEach(item => {
      const px = this.offsetX + (item.x ?? 0) * this.scale;
      const py = this.offsetY - (item.y ?? 0) * this.scale;
      this.points.push({ ...item, px, py });

      const cId = item.cluster ?? -1;
      if (cId !== -1) {
        if (!clusters[cId]) clusters[cId] = [];
        clusters[cId].push({ px, py, color: item.cluster_color || '#4cc9f0' });
      }
    });

    // Draw cluster constellation lines & dynamic nebula halos
    Object.entries(clusters).forEach(([cId, group]) => {
      if (group.length < 2) return;
      const color = group[0].color;

      const avgX = group.reduce((acc, p) => acc + p.px, 0) / group.length;
      const avgY = group.reduce((acc, p) => acc + p.py, 0) / group.length;
      const maxSpread = Math.max(70, ...group.map(p => Math.hypot(p.px - avgX, p.py - avgY)));
      const haloRadius = maxSpread + 45;

      const grad = ctx.createRadialGradient(avgX, avgY, 8, avgX, avgY, haloRadius);
      grad.addColorStop(0, color + '26');
      grad.addColorStop(0.6, color + '0d');
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(avgX, avgY, haloRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = color + '44';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < group.length; i++) {
        for (let j = i + 1; j < group.length; j++) {
          ctx.moveTo(group[i].px, group[i].py);
          ctx.lineTo(group[j].px, group[j].py);
        }
      }
      ctx.stroke();
    });

    // Draw Image Nodes (circular thumbnails with glowing cluster rings)
    // Draw non-hovered first, hovered/selected last so they sit cleanly on top
    const orderedPoints = [...this.points].sort((a, b) => {
      const aPri = (this.hoveredItem?.filename === a.filename ? 2 : 0) + (this.selectedItem?.filename === a.filename ? 1 : 0);
      const bPri = (this.hoveredItem?.filename === b.filename ? 2 : 0) + (this.selectedItem?.filename === b.filename ? 1 : 0);
      return aPri - bPri;
    });

    orderedPoints.forEach(p => {
      const isSelected = this.selectedItem && this.selectedItem.filename === p.filename;
      const isHovered = this.hoveredItem && this.hoveredItem.filename === p.filename;
      const score = p.final || 0;
      const isTopMatch = hasMatches && score > 0.4;
      const isDimmed = hasMatches && score <= 0.15 && !isSelected && !isHovered;

      const color = p.cluster_color || '#4cc9f0';
      const baseRadius = p.cluster === -1 ? 14 : 18;
      const radius = isSelected ? 26 : (isHovered ? 24 : (isTopMatch ? 22 : baseRadius));

      ctx.save();
      if (isDimmed) {
        ctx.globalAlpha = 0.22;
      }

      // Outer ambient glow
      const glowMult = isSelected ? 2.1 : (isHovered ? 1.9 : (isTopMatch ? 1.8 : 1.45));
      const glowGrad = ctx.createRadialGradient(p.px, p.py, radius * 0.6, p.px, p.py, radius * glowMult);
      glowGrad.addColorStop(0, (isSelected ? '#70e1d1' : (isTopMatch ? '#ffd166' : color)) + '55');
      glowGrad.addColorStop(1, 'transparent');
      ctx.fillStyle = glowGrad;
      ctx.beginPath();
      ctx.arc(p.px, p.py, radius * glowMult, 0, Math.PI * 2);
      ctx.fill();

      // Circular image thumbnail or fallback core
      const thumb = this.getThumbnail(p.filename);
      ctx.beginPath();
      ctx.arc(p.px, p.py, radius, 0, Math.PI * 2);
      if (thumb) {
        ctx.save();
        ctx.clip();
        const iw = thumb.naturalWidth || thumb.width || 1;
        const ih = thumb.naturalHeight || thumb.height || 1;
        const coverScale = Math.max((radius * 2) / iw, (radius * 2) / ih);
        const dw = iw * coverScale;
        const dh = ih * coverScale;
        ctx.drawImage(thumb, p.px - dw / 2, p.py - dh / 2, dw, dh);
        ctx.restore();
      } else {
        ctx.fillStyle = isTopMatch ? '#ffd166' : color;
        ctx.fill();
      }

      // Crisp glowing border ring
      ctx.beginPath();
      ctx.arc(p.px, p.py, radius, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected ? '#70e1d1' : (isHovered ? '#ffffff' : (isTopMatch ? '#ffd166' : color));
      ctx.lineWidth = isSelected || isHovered ? 3 : (isTopMatch ? 2.5 : 2);
      ctx.stroke();

      // Sleek pill filename badge ONLY while hovering
      if (isHovered) {
        const labelText = isTopMatch
          ? `${p.filename.split('.')[0]} (${Math.round(score * 100)}%)`
          : p.filename.split('.')[0];
        ctx.font = '600 11px Inter, Segoe UI, sans-serif';
        const textWidth = ctx.measureText(labelText).width;
        const padX = 9;
        const boxW = textWidth + padX * 2;
        const boxH = 22;
        const boxX = p.px + radius + 10;
        const boxY = p.py - boxH / 2;

        ctx.fillStyle = 'rgba(10, 15, 30, 0.92)';
        ctx.strokeStyle = isSelected ? '#70e1d1' : color;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, boxW, boxH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(labelText, boxX + padX, p.py + 0.5);
      }

      ctx.restore();
    });

    // Render 2D Test Probe if active
    if (this.testProbe) {
      const pr = this.testProbe;
      const px = this.offsetX + (pr.x ?? 0) * this.scale;
      const py = this.offsetY - (pr.y ?? 0) * this.scale;

      // 1. Draw dashed energy lines to top 3 neighbors
      if (pr.neighbors && pr.neighbors.length) {
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = '#00f5d4';
        ctx.lineWidth = 1.5;
        ctx.globalAlpha = 0.85;
        pr.neighbors.slice(0, 3).forEach(n => {
          const pt = this.points.find(p => p.filename === n.filename);
          if (pt) {
            ctx.beginPath();
            ctx.moveTo(px, py);
            ctx.lineTo(pt.px, pt.py);
            ctx.stroke();
          }
        });
        ctx.restore();
      }

      // 2. Glowing Sonar Wave
      ctx.beginPath();
      ctx.arc(px, py, 28, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 209, 102, 0.20)';
      ctx.fill();
      ctx.strokeStyle = '#ffd166';
      ctx.lineWidth = 2;
      ctx.stroke();

      // 3. Probe Core
      ctx.beginPath();
      ctx.arc(px, py, 14, 0, Math.PI * 2);
      ctx.fillStyle = '#ffd166';
      ctx.fill();
      ctx.strokeStyle = '#00f5d4';
      ctx.lineWidth = 3;
      ctx.stroke();

      // 4. Target Crosshairs
      ctx.strokeStyle = '#00f5d4';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px - 20, py); ctx.lineTo(px + 20, py);
      ctx.moveTo(px, py - 20); ctx.lineTo(px, py + 20);
      ctx.stroke();

      // 5. Probe Label
      ctx.fillStyle = '#ffd166';
      ctx.font = 'bold 12px Segoe UI, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`🛰️ PROBE: ${pr.filename || 'Dropped Image'}`, px + 22, py + 4);
    }
  }

  bindEvents() {
    this.canvas.addEventListener('mousedown', e => {
      this.isDragging = true;
      this.mouseDownX = e.clientX;
      this.mouseDownY = e.clientY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });

    window.addEventListener('mouseup', () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener('mousemove', e => {
      if (this.isDragging) {
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.offsetX += dx;
        this.offsetY += dy;
        this.render();
      } else {
        this.handleHover(e);
      }
    });

    this.canvas.addEventListener('wheel', e => {
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      const factor = e.deltaY < 0 ? 1.15 : 0.85;
      const newScale = Math.max(5, Math.min(300, this.scale * factor));

      this.offsetX = mouseX - (mouseX - this.offsetX) * (newScale / this.scale);
      this.offsetY = mouseY - (mouseY - this.offsetY) * (newScale / this.scale);
      this.scale = newScale;
      this.render();
    }, { passive: false });

    this.canvas.addEventListener('click', e => {
      const dx = Math.abs(e.clientX - this.mouseDownX);
      const dy = Math.abs(e.clientY - this.mouseDownY);
      if (dx > 6 || dy > 6) return;

      const rect = this.canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      let closest = null;
      let closestDist = 32 * 32;
      for (const p of this.points) {
        const ddx = p.px - mouseX;
        const ddy = p.py - mouseY;
        const dist2 = ddx * ddx + ddy * ddy;
        if (dist2 < closestDist) {
          closestDist = dist2;
          closest = p;
        }
      }
      if (closest) {
        if (this.selectedItem && this.selectedItem.filename === closest.filename) {
          // Toggle selection off if clicking the already selected item
          this.deselectItem();
        } else {
          this.selectItem(closest);
        }
      } else {
        // Clicking empty space on canvas deselects
        if (this.selectedItem) {
          this.deselectItem();
        }
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      if (this.hoveredItem) {
        this.hoveredItem = null;
        this.render();
      }
      if (this.options.onHover) {
        this.options.onHover(null, 0, 0);
      }
    });
  }

  handleHover(e) {
    const rect = this.canvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    let hit = null;
    let closestDist = 26 * 26;
    for (const p of this.points) {
      const dx = p.px - mouseX;
      const dy = p.py - mouseY;
      const dist2 = dx * dx + dy * dy;
      if (dist2 < closestDist) {
        closestDist = dist2;
        hit = p;
      }
    }

    const prevFilename = this.hoveredItem ? this.hoveredItem.filename : null;
    const nextFilename = hit ? hit.filename : null;
    if (prevFilename !== nextFilename) {
      this.hoveredItem = hit;
      this.render();
    }

    if (this.options.onHover) {
      this.options.onHover(hit, e.clientX, e.clientY);
    }
    this.canvas.style.cursor = hit ? 'pointer' : (this.isDragging ? 'grabbing' : 'grab');
  }

  selectItem(item) {
    this.selectedItem = item;
    this.render();
    if (this.options.onSelect) {
      this.options.onSelect(item);
    }
  }

  deselectItem() {
    this.selectedItem = null;
    this.render();
    if (this.options.onSelect) {
      this.options.onSelect(null);
    }
  }

  setTestProbe(probe, neighbors = []) {
    this.testProbe = { ...probe, neighbors };
    // Center 2D map on probe
    if (probe.x !== undefined && probe.y !== undefined) {
      this.offsetX = this.width / 2 - probe.x * this.scale;
      this.offsetY = this.height / 2 + probe.y * this.scale;
    }
    this.render();
  }

  clearTestProbe() {
    this.testProbe = null;
    this.render();
  }
}

window.Galaxy2D = Galaxy2D;
