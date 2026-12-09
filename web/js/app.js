/**
 * ZERO-TEXT: MAIN APPLICATION CONTROLLER (v2.5)
 * Coordinates:
 * - 3D Visual Galaxy with Camera Fly-To & Search Spotlight
 * - 2D Semantic Star Map with Smooth Centering
 * - Card Gallery Grid
 * - Intelligent AI Weight Decider (CLIP vs OCR vs Dominant Colour)
 * - 1-Click Scoring Presets
 * - Full Galaxy / Search Bar Visibility Toggle
 * - Rapid Ingestion & Directory Ingestion Pipeline
 */

document.addEventListener('DOMContentLoaded', () => {
  // Application State
  const state = {
    allImages: [],
    displayedImages: [],
    selectedItem: null,
    activeView: 'galaxy3d', // 'galaxy3d' | 'galaxy2d' | 'grid'
    activeClusterFilter: null,
    autoWeights: true,
    weights: {
      clip: 0.50,
      ocr: 0.25,
      colour: 0.25,
    },
    currentMatchIndex: 0,
    searchDebounceTimer: null,
    lightboxZoom: 1.0,
    activeSearch: null, // { type: 'text'|'sketch', query: string, sketchData: string, textHint: string, timestamp: number }
    feedbackHistory: {}, // searchKey -> { feedback: 'positive'|'negative', message: string, enriched: boolean, already_exists: boolean }
    smartVocab: [], // In-Galaxy dynamic dataset vocabulary chips
  };

  // UI Elements
  const el = {
    // Stats
    statTotal: document.getElementById('stat-total'),
    statClusters: document.getElementById('stat-clusters'),
    statText: document.getElementById('stat-text'),

    // Loading banner
    loadingBanner: document.getElementById('loading-banner'),
    loadingBannerMsg: document.getElementById('loading-banner-msg'),

    // Full Galaxy toggle
    btnToggleSearchBar: document.getElementById('btn-toggle-search-bar'),
    searchHub: document.getElementById('hero-search-hub') || document.querySelector('.search-hub, .hero-search-hub'),

    // View tabs
    tabGalaxy3d: document.getElementById('tab-galaxy3d'),
    tabGalaxy2d: document.getElementById('tab-galaxy2d'),
    tabGrid: document.getElementById('tab-grid'),
    viewGalaxy3d: document.getElementById('view-galaxy3d'),
    viewGalaxy2d: document.getElementById('view-galaxy2d'),
    viewGrid: document.getElementById('view-grid'),

    // Search
    searchInput: document.getElementById('search-input'),
    searchBtn: document.getElementById('search-btn'),
    searchClearBtn: document.getElementById('search-clear-btn'),
    weightsToggleBtn: document.getElementById('weights-toggle-btn'),
    weightsDrawer: document.getElementById('weights-drawer'),
    weightClipSlider: document.getElementById('weight-clip'),
    weightOcrSlider: document.getElementById('weight-ocr'),
    weightColourSlider: document.getElementById('weight-colour'),
    weightClipVal: document.getElementById('val-clip'),
    weightOcrVal: document.getElementById('val-ocr'),
    weightColourVal: document.getElementById('val-colour'),
    clusterPillsContainer: document.getElementById('cluster-pills'),
    queryInsights: document.getElementById('query-insights'),
    searchSuggestions: document.getElementById('search-suggestions'),

    // AI Decider & Presets
    deciderLabel: document.getElementById('decider-label'),
    deciderReason: document.getElementById('decider-reason'),
    presetPills: document.querySelectorAll('.preset-pill'),

    // 3D & 2D Spotlight HUDs
    spotlight3dHud: document.getElementById('spotlight-3d-hud'),
    spotlight3dTitle: document.getElementById('spotlight-3d-title'),
    spotlight3dScore: document.getElementById('spotlight-3d-score'),
    spotlight3dPrev: document.getElementById('spotlight-3d-prev'),
    spotlight3dNext: document.getElementById('spotlight-3d-next'),

    spotlight2dHud: document.getElementById('spotlight-2d-hud'),
    spotlight2dTitle: document.getElementById('spotlight-2d-title'),
    spotlight2dScore: document.getElementById('spotlight-2d-score'),
    spotlight2dNext: document.getElementById('spotlight-2d-next'),

    // Grid
    gridWrapper: document.getElementById('grid-wrapper'),

    // Tooltip
    tooltip: document.getElementById('galaxy-tooltip'),
    tooltipThumb: document.getElementById('tooltip-thumb'),
    tooltipTitle: document.getElementById('tooltip-title'),
    tooltipCluster: document.getElementById('tooltip-cluster'),
    tooltipScore: document.getElementById('tooltip-score'),

    // Inspector
    drawer: document.getElementById('inspector-drawer'),
    drawerCloseBtn: document.getElementById('drawer-close-btn'),
    drawerTitle: document.getElementById('drawer-title'),
    drawerPreview: document.getElementById('drawer-preview'),
    drawerPreviewWrap: document.getElementById('drawer-preview-wrap'),
    drawerScoreFinal: document.getElementById('score-final'),
    drawerScoreClip: document.getElementById('score-clip'),
    drawerScoreOcr: document.getElementById('score-ocr'),
    drawerScoreColor: document.getElementById('score-color'),
    drawerClusterTag: document.getElementById('drawer-cluster-tag'),
    drawerMembership: document.getElementById('drawer-membership'),
    drawerCoords2d: document.getElementById('drawer-coords-2d'),
    drawerCoords3d: document.getElementById('drawer-coords-3d'),
    drawerPalette: document.getElementById('drawer-palette'),
    drawerOcrText: document.getElementById('drawer-ocr-text'),
    drawerCopyOcrBtn: document.getElementById('drawer-copy-ocr-btn'),
    drawerSimilarBtn: document.getElementById('drawer-similar-btn'),
    drawerCopyPathBtn: document.getElementById('drawer-copy-path-btn'),
    drawerDeleteBtn: document.getElementById('drawer-delete-btn'),

    // Search Result Feedback & Dataset Enrichment
    feedbackCard: document.getElementById('search-feedback-card'),
    feedbackMeta: document.getElementById('feedback-search-meta'),
    feedbackActions: document.getElementById('feedback-actions'),
    feedbackBtnYes: document.getElementById('feedback-btn-yes'),
    feedbackBtnNo: document.getElementById('feedback-btn-no'),
    feedbackStatus: document.getElementById('feedback-status'),

    // Delete Confirmation Modal
    modalDeleteConfirm: document.getElementById('modal-delete-confirm'),
    deleteConfirmThumb: document.getElementById('delete-confirm-thumb'),
    deleteConfirmFilename: document.getElementById('delete-confirm-filename'),
    deleteCancelBtn: document.getElementById('delete-cancel-btn'),
    deleteCancelX: document.getElementById('delete-cancel-x'),
    deleteConfirmBtn: document.getElementById('delete-confirm-btn'),

    // Lightbox Modal
    modalLightbox: document.getElementById('modal-lightbox'),
    lightboxImg: document.getElementById('lightbox-img'),
    lightboxTitle: document.getElementById('lightbox-title'),
    lightboxScore: document.getElementById('lightbox-score'),
    lightboxClusterBadge: document.getElementById('lightbox-cluster-badge'),
    lightboxDims: document.getElementById('lightbox-dims'),
    lightboxPath: document.getElementById('lightbox-path'),
    closeLightboxBtn: document.getElementById('close-lightbox-btn'),
    lightboxZoomIn: document.getElementById('lightbox-zoom-in'),
    lightboxZoomOut: document.getElementById('lightbox-zoom-out'),
    lightboxZoomReset: document.getElementById('lightbox-zoom-reset'),
    lightboxViewport: document.getElementById('lightbox-viewport'),

    // Sketch Modal
    btnOpenSketch: document.getElementById('btn-open-sketch'),
    modalSketch: document.getElementById('modal-sketch'),
    closeSketchBtn: document.getElementById('close-sketch-btn'),
    btnSearchSketch: document.getElementById('btn-search-sketch'),
    btnClearSketch: document.getElementById('btn-clear-sketch'),
    toolPen: document.getElementById('tool-pen'),
    toolEraser: document.getElementById('tool-eraser'),
    toolBucket: document.getElementById('tool-bucket'),
    btnUndoSketch: document.getElementById('btn-undo-sketch'),
    btnRedoSketch: document.getElementById('btn-redo-sketch'),

    // Add Images Modal
    btnOpenAdd: document.getElementById('btn-open-add'),
    modalAdd: document.getElementById('modal-add'),
    closeAddBtn: document.getElementById('close-add-btn'),
    tabUploadFiles: document.getElementById('tab-upload-files'),
    tabScanDir: document.getElementById('tab-scan-dir'),
    bodyUploadFiles: document.getElementById('body-upload-files'),
    bodyScanDir: document.getElementById('body-scan-dir'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('file-input'),
    dirInput: document.getElementById('dir-input'),
    btnBrowseDir: document.getElementById('btn-browse-dir'),
    btnScanDir: document.getElementById('btn-scan-dir'),
    progressContainer: document.getElementById('progress-container'),
    progressFill: document.getElementById('progress-fill'),
    progressPercent: document.getElementById('progress-percent'),
    progressStep: document.getElementById('progress-step'),
    progressLogs: document.getElementById('progress-logs'),

    // 3D HUD
    hudReset: document.getElementById('hud-reset'),
    hudSpin: document.getElementById('hud-spin'),
    hudLines: document.getElementById('hud-lines'),

    // 2D Controls
    mapZoomIn: document.getElementById('map-zoom-in'),
    mapZoomOut: document.getElementById('map-zoom-out'),
    mapFit: document.getElementById('map-fit'),

    // Recluster
    btnRecluster: document.getElementById('btn-recluster'),
    toast: document.getElementById('toast'),
    btnStartTour: document.getElementById('btn-start-tour'),
  };

  // -------------------------------------------------------------
  // INITIALIZE GALAXY ENGINES
  // -------------------------------------------------------------
  const galaxy3d = new Galaxy3D('galaxy3d-canvas', {
    onSelect: item => item ? selectItem(item) : deselectItem(),
    onHover: (item, x, y) => showTooltip(item, x, y),
  });

  const galaxy2d = new Galaxy2D('galaxy2d-canvas', {
    onSelect: item => item ? selectItem(item) : deselectItem(),
    onHover: (item, x, y) => showTooltip(item, x, y),
  });

  const sketchStudio = new SketchStudio('sketch-canvas');

  // -------------------------------------------------------------
  // UTILITIES & TOAST NOTIFICATIONS
  // -------------------------------------------------------------
  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  let toastTimer = null;
  function showToast(message, duration = 3000) {
    if (!el.toast) return;
    el.toast.textContent = message;
    el.toast.style.display = 'block';
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.style.display = 'none';
      toastTimer = null;
    }, duration);
  }

  async function copyToClipboard(text, successMsg) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text || '');
      } else {
        const ta = document.createElement('textarea');
        ta.value = text || '';
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      showToast(successMsg);
    } catch (err) {
      console.warn('Clipboard copy notice:', err);
      showToast('Unable to copy to clipboard.');
    }
  }

  // -------------------------------------------------------------
  // FULL GALAXY VIEW TOGGLE
  // -------------------------------------------------------------
  let isSearchVisible = true;
  let previousSearchVisibleState = null;

  function setFullGalaxyMode(enableFullMode) {
    isSearchVisible = !enableFullMode;
    const hub = el.searchHub || document.getElementById('hero-search-hub');
    if (hub) {
      hub.style.display = isSearchVisible ? 'flex' : 'none';
    }
    if (el.btnToggleSearchBar) {
      const labelEl = el.btnToggleSearchBar.querySelector('span');
      if (labelEl) {
        labelEl.textContent = isSearchVisible ? 'Toggle Full Galaxy Mode' : 'Show Search Bar';
      }
    }
    if (galaxy3d && typeof galaxy3d.resize === 'function') galaxy3d.resize();
    if (galaxy2d && typeof galaxy2d.resize === 'function') galaxy2d.resize();
  }

  if (el.btnToggleSearchBar && el.searchHub) {
    el.btnToggleSearchBar.addEventListener('click', () => {
      setFullGalaxyMode(isSearchVisible);
      previousSearchVisibleState = null;
      const moreMenuPane = document.getElementById('more-menu-pane');
      if (moreMenuPane) moreMenuPane.classList.remove('open');
    });
  }

  // -------------------------------------------------------------
  // DYNAMIC BACKEND ENDPOINT DISCOVERY & RESOLUTION
  // -------------------------------------------------------------
  let apiBaseUrl = '';

  function apiUrl(path) {
    if (!path.startsWith('/')) path = '/' + path;
    return (apiBaseUrl ? apiBaseUrl : '') + path;
  }
  window.zeroTextApiUrl = apiUrl;

  async function resolveWorkingBackend() {
    // Try current origin first (if loaded over HTTP/HTTPS)
    const originsToTest = [];
    if (window.location.protocol === 'http:' || window.location.protocol === 'https:') {
      originsToTest.push('');
    }
    // Also test common local server addresses
    originsToTest.push('http://127.0.0.1:8000', 'http://127.0.0.1:8080', 'http://localhost:8000', 'http://localhost:8080');

    for (const base of originsToTest) {
      try {
        const controller = new AbortController();
        const tid = setTimeout(() => controller.abort(), 1200);
        const res = await fetch(`${base}/api/status`, { signal: controller.signal });
        clearTimeout(tid);
        if (res.ok) {
          apiBaseUrl = base;
          console.log(`[ZeroText] Connected to backend at: ${base || window.location.origin}`);
          return base;
        }
      } catch (e) {
        // Continue trying next
      }
    }
    return '';
  }

  // -------------------------------------------------------------
  // DATA FETCHING & SYNCHRONIZATION
  // -------------------------------------------------------------
  async function loadInitialData(retries = 10, delay = 1200) {
    for (let attempt = 1; attempt <= retries; attempt++) {
      try {
        await resolveWorkingBackend();

        const [statusRes, imagesRes, vocabRes] = await Promise.all([
          fetch(apiUrl('/api/status')).then(r => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
          }),
          fetch(apiUrl('/api/images')).then(r => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
          }),
          fetch(apiUrl('/api/vocabulary')).then(r => r.json()).catch(() => ({ chips: [] })),
        ]);

        if (el.loadingBanner) el.loadingBanner.style.display = 'none';

        try {
          updateStats(statusRes);
          state.allImages = imagesRes || [];
          state.displayedImages = [...(imagesRes || [])];
          state.smartVocab = (vocabRes && vocabRes.chips) ? vocabRes.chips : [];

          buildClusterPills();
          renderSmartVocabChips();
          updateAllViews();
        } catch (renderErr) {
          console.error('[ZeroText] UI initial render notice:', renderErr);
        }

        return;
      } catch (err) {
        console.warn(`[ZeroText] Backend connection attempt ${attempt}/${retries} failed:`, err);
        if (attempt < retries) {
          if (el.loadingBanner) {
            el.loadingBanner.style.display = 'flex';
            const msg = document.getElementById('loading-banner-msg');
            if (msg) msg.textContent = `Connecting to Search the Scatter AI engine (attempt ${attempt}/${retries})…`;
          }
          await new Promise(res => setTimeout(res, delay));
        } else {
          console.error('Failed to load initial data after retries:', err);
          showToast('Could not connect to Search the Scatter backend. Please ensure server is running.');
        }
      }
    }
  }

  function updateStats(status) {
    if (el.statTotal) el.statTotal.textContent = status.total_images;
    if (el.statClusters) el.statClusters.textContent = status.clusters_count;
    if (el.statText) el.statText.textContent = status.text_bearing_images;
  }

  function updateAllViews() {
    if (state.selectedItem) {
      if (galaxy3d) galaxy3d.selectedItem = state.selectedItem;
      if (galaxy2d) galaxy2d.selectedItem = state.selectedItem;
    }
    try {
      if (galaxy3d) galaxy3d.setItems(state.displayedImages);
    } catch (e3d) {
      console.warn('[ZeroText] 3D galaxy update notice:', e3d);
    }
    try {
      if (galaxy2d) galaxy2d.setItems(state.displayedImages);
    } catch (e2d) {
      console.warn('[ZeroText] 2D star map update notice:', e2d);
    }
    try {
      renderGrid(state.displayedImages);
    } catch (egrid) {
      console.warn('[ZeroText] Gallery grid update notice:', egrid);
    }
  }

  // -------------------------------------------------------------
  // CLUSTER FILTER PILLS
  // -------------------------------------------------------------
  function buildClusterPills() {
    const container = el.clusterPillsContainer;
    if (!container) return;
    container.innerHTML = '';

    const allPill = document.createElement('span');
    allPill.className = `cluster-pill ${state.activeClusterFilter === null ? 'active' : ''}`;
    allPill.innerHTML = `All (${state.allImages.length})`;
    allPill.addEventListener('click', () => filterByCluster(null));
    container.appendChild(allPill);

    const clustersMap = {};
    state.allImages.forEach(it => {
      const c = it.cluster ?? -1;
      if (!clustersMap[c]) clustersMap[c] = [];
      clustersMap[c].push(it);
    });

    const sortedClusterIds = Object.keys(clustersMap).map(Number).sort((a, b) => a - b);
    sortedClusterIds.forEach(cId => {
      if (cId === -1) return;
      const count = clustersMap[cId].length;
      const pill = document.createElement('span');
      pill.className = `cluster-pill ${state.activeClusterFilter === cId ? 'active' : ''}`;
      const color = clustersMap[cId][0].cluster_color || '#4cc9f0';
      pill.innerHTML = `<span class="cluster-dot" style="background:${color}"></span> Cluster ${cId} (${count})`;
      pill.addEventListener('click', () => filterByCluster(cId));
      container.appendChild(pill);
    });

    if (clustersMap[-1]) {
      const noisePill = document.createElement('span');
      noisePill.className = `cluster-pill ${state.activeClusterFilter === -1 ? 'active' : ''}`;
      noisePill.innerHTML = `<span class="cluster-dot" style="background:#8b96a8"></span> Noise (${clustersMap[-1].length})`;
      noisePill.addEventListener('click', () => filterByCluster(-1));
      container.appendChild(noisePill);
    }
  }

  function filterByCluster(cId) {
    state.activeClusterFilter = cId;
    buildClusterPills();

    if (cId === null) {
      state.displayedImages = [...state.allImages];
    } else {
      state.displayedImages = state.allImages.filter(it => it.cluster === cId);
    }
    updateAllViews();
  }

  // -------------------------------------------------------------
  // LIVE-TYPING SEARCH SUGGESTIONS (AUTOCOMPLETE)
  // -------------------------------------------------------------
  let activeSuggestionIdx = -1;

  function hideSearchSuggestions() {
    if (el.searchSuggestions) {
      el.searchSuggestions.style.display = 'none';
      el.searchSuggestions.innerHTML = '';
    }
    activeSuggestionIdx = -1;
  }

  function renderSmartVocabChips(filterQuery = '') {
    const box = el.searchSuggestions;
    if (!box) return;

    const query = (filterQuery || '').trim().toLowerCase();
    if (!query) {
      hideSearchSuggestions();
      return;
    }

    let candidateChips = (state.smartVocab || []).filter(chip =>
      chip.text.toLowerCase().includes(query)
    );

    // Sort matches: startsWith first, then alphabetical
    candidateChips.sort((a, b) => {
      const aStarts = a.text.toLowerCase().startsWith(query);
      const bStarts = b.text.toLowerCase().startsWith(query);
      if (aStarts && !bStarts) return -1;
      if (!aStarts && bStarts) return 1;
      return a.text.localeCompare(b.text);
    });

    if (!candidateChips.length) {
      hideSearchSuggestions();
      return;
    }

    box.innerHTML = '';
    activeSuggestionIdx = -1;
    const visibleChips = candidateChips.slice(0, 10);

    visibleChips.forEach((chip, idx) => {
      const itemEl = document.createElement('div');
      itemEl.className = 'search-suggestion-item';
      itemEl.setAttribute('role', 'option');
      itemEl.dataset.term = chip.text;

      let iconHtml = '';
      if (chip.category === 'colour' && chip.hex) {
        iconHtml = `<span class="vocab-color-dot" style="background:${chip.hex};"></span>`;
      } else {
        iconHtml = `<span class="vocab-chip-icon">${chip.icon || '✦'}</span>`;
      }

      let textHtml = escapeHtml(chip.text);
      const matchIdx = textHtml.toLowerCase().indexOf(query);
      if (matchIdx !== -1) {
        const match = textHtml.substr(matchIdx, query.length);
        textHtml = `${textHtml.substring(0, matchIdx)}<mark>${match}</mark>${textHtml.substring(matchIdx + query.length)}`;
      }

      let badgeHtml = '';
      if (chip.category === 'ocr') {
        badgeHtml = `<span class="search-suggestion-badge">${chip.count > 1 ? `${chip.count} OCR` : 'OCR'}</span>`;
      } else if (chip.category === 'colour') {
        badgeHtml = `<span class="search-suggestion-badge">Color</span>`;
      } else {
        badgeHtml = `<span class="search-suggestion-badge">Concept</span>`;
      }

      itemEl.innerHTML = `
        <div class="search-suggestion-left">
          ${iconHtml}
          <span class="search-suggestion-text">${textHtml}</span>
        </div>
        ${badgeHtml}
      `;

      itemEl.addEventListener('mousedown', e => {
        e.preventDefault();
        el.searchInput.value = chip.text;
        el.searchClearBtn.style.display = 'flex';
        hideSearchSuggestions();
        performHybridSearch();
      });

      box.appendChild(itemEl);
    });

    box.style.display = 'block';
  }

  // -------------------------------------------------------------
  // VIEW SWITCHER
  // -------------------------------------------------------------
  function setView(viewName) {
    state.activeView = viewName;

    el.tabGalaxy3d.classList.toggle('active', viewName === 'galaxy3d');
    el.tabGalaxy2d.classList.toggle('active', viewName === 'galaxy2d');
    el.tabGrid.classList.toggle('active', viewName === 'grid');

    el.viewGalaxy3d.classList.toggle('active', viewName === 'galaxy3d');
    el.viewGalaxy2d.classList.toggle('active', viewName === 'galaxy2d');
    el.viewGrid.classList.toggle('active', viewName === 'grid');

    if (viewName === 'galaxy3d' && galaxy3d) {
      if ((!galaxy3d.items || !galaxy3d.items.length) && state.displayedImages.length) {
        galaxy3d.setItems(state.displayedImages);
      }
      galaxy3d.resize();
    }
    if (viewName === 'galaxy2d' && galaxy2d) {
      if ((!galaxy2d.items || !galaxy2d.items.length) && state.displayedImages.length) {
        galaxy2d.setItems(state.displayedImages);
      }
      galaxy2d.resize();
      galaxy2d.fitView();
      galaxy2d.render();
    }
    if (viewName === 'grid') {
      renderGrid(state.displayedImages);
    }
  }

  el.tabGalaxy3d.addEventListener('click', () => setView('galaxy3d'));
  el.tabGalaxy2d.addEventListener('click', () => setView('galaxy2d'));
  el.tabGrid.addEventListener('click', () => setView('grid'));

  // -------------------------------------------------------------
  // GALLERY GRID RENDERING
  // -------------------------------------------------------------
  function renderGrid(items) {
    const wrapper = el.gridWrapper;
    wrapper.innerHTML = '';

    if (!items.length) {
      wrapper.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:60px;color:var(--text-muted)">No images match your query.</div>';
      return;
    }

    items.forEach(item => {
      const card = document.createElement('div');
      card.className = `image-card ${state.selectedItem && state.selectedItem.filename === item.filename ? 'active' : ''}`;

      const clusterLabel = item.cluster === -1 ? 'Noise' : `C${item.cluster}`;
      const clusterColor = item.cluster_color || '#4cc9f0';
      const scorePct = item.final !== undefined && item.final > 0 ? Math.round(item.final * 100) : null;

      let paletteHtml = '';
      if (item.dominant_colours && item.dominant_colours.length) {
        paletteHtml = '<div class="card-palette">';
        item.dominant_colours.forEach(c => {
          paletteHtml += `<div class="palette-slice" style="width:${c.percentage}%;background:${c.hex}"></div>`;
        });
        paletteHtml += '</div>';
      }

      const safeFilename = escapeHtml(item.filename);
      const safeOcrPreview = escapeHtml(item.full_text || 'No text detected in image');

      card.innerHTML = `
        <div class="card-img-wrap">
          <img class="card-img" src="${apiUrl('/api/image/')}${encodeURIComponent(item.filename)}" loading="lazy" alt="${safeFilename}" />
          <span class="card-cluster-badge" style="background:${clusterColor}">${clusterLabel}</span>
          ${scorePct !== null ? `<span class="card-score-badge">${scorePct}%</span>` : ''}
          ${item.has_text || (item.full_text && item.full_text.trim()) ? '<span class="card-ocr-tag">OCR</span>' : ''}
        </div>
        <div class="card-body">
          <div class="card-title" title="${safeFilename}">${safeFilename}</div>
          <div class="card-ocr-preview">${safeOcrPreview}</div>
          ${paletteHtml}
        </div>
      `;

      card.addEventListener('click', () => {
        if (state.selectedItem && state.selectedItem.filename === item.filename) {
          deselectItem();
        } else {
          selectItem(item);
        }
      });
      card.addEventListener('dblclick', () => openFullScreen(item));
      wrapper.appendChild(card);
    });
  }

  // -------------------------------------------------------------
  // TOOLTIP RENDERING
  // -------------------------------------------------------------
  function showTooltip(item, mouseX, mouseY) {
    if (!item) {
      el.tooltip.style.display = 'none';
      return;
    }

    el.tooltipThumb.src = apiUrl(`/api/image/${encodeURIComponent(item.filename)}`);
    el.tooltipTitle.textContent = item.filename;

    const clusterLabel = item.cluster === -1 ? 'Noise / Outlier' : `Cluster ${item.cluster}`;
    el.tooltipCluster.textContent = clusterLabel;
    el.tooltipCluster.style.color = item.cluster_color || '#4cc9f0';

    if (item.final !== undefined && item.final > 0) {
      el.tooltipScore.textContent = `${Math.round(item.final * 100)}% match`;
      el.tooltipScore.style.display = 'inline-block';
    } else {
      el.tooltipScore.style.display = 'none';
    }

    const TW = 190, TH = 145;
    let tx = mouseX + 14;
    let ty = mouseY - TH / 2;
    if (tx + TW > window.innerWidth) tx = mouseX - TW - 14;
    if (ty < 0) ty = 8;
    if (ty + TH > window.innerHeight) ty = window.innerHeight - TH - 8;

    el.tooltip.style.left = `${tx}px`;
    el.tooltip.style.top = `${ty}px`;
    el.tooltip.style.display = 'block';
  }

  // -------------------------------------------------------------
  // SELECTION & IMAGE INSPECTION DRAWER
  // -------------------------------------------------------------
  let searchAutoUnselectTimer = null;

  function clearSearchAutoUnselect() {
    if (searchAutoUnselectTimer) {
      clearTimeout(searchAutoUnselectTimer);
      searchAutoUnselectTimer = null;
    }
  }

  function scheduleSearchAutoUnselect(delay = 2500) {
    // Disabled: User requested right inspector drawer & selected item remain open
    // until explicitly unselected by the user.
    clearSearchAutoUnselect();
  }

  function deselectItem() {
    clearSearchAutoUnselect();
    state.selectedItem = null;

    if (galaxy3d) {
      galaxy3d.selectedItem = null;
      if (galaxy3d.useThree) galaxy3d.buildThreeScene();
      else if (galaxy3d.renderCanvasFallback) galaxy3d.renderCanvasFallback();
    }
    if (galaxy2d) {
      galaxy2d.selectedItem = null;
      if (galaxy2d.render) galaxy2d.render();
    }

    document.querySelectorAll('.image-card.active').forEach(c => c.classList.remove('active'));
    if (el.drawer) el.drawer.classList.remove('open');
    hideSpotlightHUD();
  }

  function selectItem(item) {
    if (!item) {
      deselectItem();
      return;
    }
    state.selectedItem = item;

    galaxy3d.selectedItem = item;
    galaxy2d.selectedItem = item;
    if (galaxy2d.render) galaxy2d.render();
    if (galaxy3d.useThree) galaxy3d.buildThreeScene();

    document.querySelectorAll('.image-card').forEach(c => {
      const title = c.querySelector('.card-title');
      if (title && title.textContent === item.filename) {
        c.classList.add('active');
        c.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } else {
        c.classList.remove('active');
      }
    });

    // Populate Drawer
    el.drawerTitle.textContent = item.filename;
    el.drawerPreview.src = apiUrl(`/api/image/${encodeURIComponent(item.filename)}`);

    const finalPct = Math.round((item.final ?? 0) * 100);
    const clipPct = Math.round((item.clip ?? 0) * 100);
    const ocrPct = Math.round((item.ocr ?? 0) * 100);
    const colPct = Math.round((item.colour ?? 0) * 100);

    el.drawerScoreFinal.textContent = `${finalPct}%`;
    el.drawerScoreClip.textContent = `${clipPct}%`;
    el.drawerScoreOcr.textContent = `${ocrPct}%`;
    el.drawerScoreColor.textContent = `${colPct}%`;

    const cId = item.cluster ?? -1;
    el.drawerClusterTag.textContent = cId === -1 ? 'Noise' : `Cluster ${cId}`;
    el.drawerClusterTag.style.background = item.cluster_color || '#4cc9f0';
    el.drawerMembership.textContent = `${Math.round((item.membership_probability ?? 0) * 100)}%`;

    const x2 = (item.x ?? 0).toFixed(2);
    const y2 = (item.y ?? 0).toFixed(2);
    el.drawerCoords2d.textContent = `(${x2}, ${y2})`;

    const x3 = (item.x3d ?? item.x ?? 0).toFixed(2);
    const y3 = (item.y3d ?? item.y ?? 0).toFixed(2);
    const z3 = (item.z3d ?? item.z ?? 0).toFixed(2);
    el.drawerCoords3d.textContent = `(${x3}, ${y3}, ${z3})`;

    el.drawerPalette.innerHTML = '';
    const dominant = item.dominant_colours || [];
    if (dominant.length) {
      dominant.forEach(c => {
        const chip = document.createElement('div');
        chip.className = 'color-chip';
        chip.innerHTML = `
          <span class="color-chip-swatch" style="background:${c.hex}"></span>
          <span>${c.hex} (${c.percentage}%)</span>
        `;
        chip.title = `Search by color ${c.hex}`;
        chip.addEventListener('click', () => searchByColor(c.hex));
        el.drawerPalette.appendChild(chip);
      });
    } else {
      el.drawerPalette.innerHTML = '<span style="color:var(--text-dim);font-size:0.75rem">No palette extracted</span>';
    }

    const ocrText = (item.full_text || '').trim();
    el.drawerOcrText.textContent = ocrText || '[No readable text detected in this image]';

    el.drawerCopyOcrBtn.onclick = () => {
      copyToClipboard(ocrText, 'OCR text copied to clipboard!');
    };

    el.drawerCopyPathBtn.onclick = () => {
      copyToClipboard(item.path, 'Image path copied!');
    };

    el.drawerSimilarBtn.onclick = () => {
      searchSimilar(item.filename);
    };

    // Sync active highlight in floating results dock
    document.querySelectorAll('.result-dock-card').forEach(c => {
      c.classList.toggle('active', c.dataset.filename === item.filename);
    });

    // Update Search Result Feedback Component
    updateFeedbackUI(item);

    el.drawer.classList.add('open');
  }

  if (el.drawer) {
    el.drawer.addEventListener('pointerdown', () => clearSearchAutoUnselect());
  }

  // -------------------------------------------------------------
  // SEARCH RESULT FEEDBACK & DATASET ENRICHMENT LOGIC
  // -------------------------------------------------------------
  function getSearchKey(item) {
    if (!state.activeSearch || !item) return null;
    if (state.activeSearch.type === 'text') {
      return `text:${(state.activeSearch.query || '').toLowerCase().trim()}:${item.filename}`;
    } else if (state.activeSearch.type === 'sketch') {
      const skId = state.activeSearch.sketchData ? state.activeSearch.sketchData.slice(-32) : 'sketch';
      return `sketch:${skId}:${item.filename}`;
    }
    return null;
  }

  function updateFeedbackUI(item) {
    if (!el.feedbackCard) return;

    // Only show feedback enrichment widget for text or sketch searches
    if (!state.activeSearch || !item || !['text', 'sketch'].includes(state.activeSearch.type)) {
      el.feedbackCard.style.display = 'none';
      return;
    }

    el.feedbackCard.style.display = 'block';
    if (el.feedbackMeta) {
      el.feedbackMeta.textContent = state.activeSearch.type === 'sketch' ? 'Sketch Match' : 'Text Match';
    }

    const key = getSearchKey(item);
    const existing = key ? state.feedbackHistory[key] : null;

    if (existing) {
      // Once submitted, disable or replace the feedback options to prevent repeated submissions
      if (el.feedbackActions) el.feedbackActions.style.display = 'none';
      if (el.feedbackStatus) {
        el.feedbackStatus.style.display = 'flex';
        const isPos = existing.feedback === 'positive';
        el.feedbackStatus.className = `feedback-status ${existing.already_exists ? 'existing' : isPos ? 'positive' : 'negative'}`;
        const icon = isPos ? '✓' : '✕';
        const safeMsg = escapeHtml(existing.message || (isPos ? 'Feedback recorded — Dataset enriched' : 'Feedback recorded — Marked inaccurate'));
        el.feedbackStatus.innerHTML = `<span>${icon}</span> <span>${safeMsg}</span>`;
      }
    } else {
      // Show active Yes / No options for this search result
      if (el.feedbackActions) el.feedbackActions.style.display = 'flex';
      if (el.feedbackBtnYes) el.feedbackBtnYes.disabled = false;
      if (el.feedbackBtnNo) el.feedbackBtnNo.disabled = false;
      if (el.feedbackStatus) el.feedbackStatus.style.display = 'none';
    }
  }

  async function submitFeedback(feedbackType) {
    if (!state.activeSearch || !state.selectedItem) return;
    const item = state.selectedItem;
    const key = getSearchKey(item);
    if (!key) return;

    // Prevent repeated submission
    if (state.feedbackHistory[key]) return;

    if (el.feedbackBtnYes) el.feedbackBtnYes.disabled = true;
    if (el.feedbackBtnNo) el.feedbackBtnNo.disabled = true;

    try {
      const payload = {
        search_type: state.activeSearch.type,
        feedback: feedbackType,
        filename: item.filename,
        query: state.activeSearch.query || '',
        sketch_data: state.activeSearch.sketchData || '',
        text_hint: state.activeSearch.textHint || '',
        score: item.final ?? item.clip ?? 0,
        cluster: item.cluster ?? -1,
      };

      const res = await fetch(apiUrl('/api/feedback'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Feedback submission failed');
      }

      // Preserve feedback state for the current search session
      state.feedbackHistory[key] = {
        feedback: feedbackType,
        message: data.message,
        enriched: data.enriched,
        already_exists: data.already_exists,
      };

      updateFeedbackUI(item);
      showToast(feedbackType === 'positive' ? `✓ ${data.message}` : `✕ ${data.message}`);
    } catch (err) {
      console.error('Feedback error:', err);
      showToast(`Feedback error: ${err.message}`);
      if (el.feedbackBtnYes) el.feedbackBtnYes.disabled = false;
      if (el.feedbackBtnNo) el.feedbackBtnNo.disabled = false;
    }
  }

  if (el.feedbackBtnYes) {
    el.feedbackBtnYes.addEventListener('click', () => submitFeedback('positive'));
  }
  if (el.feedbackBtnNo) {
    el.feedbackBtnNo.addEventListener('click', () => submitFeedback('negative'));
  }

  el.drawerCloseBtn.addEventListener('click', () => {
    deselectItem();
    const dock = document.getElementById('results-dock');
    const dockHidden = !dock || dock.style.display === 'none';
    if (state.activeSearch && dockHidden) {
      clearSearch();
    }
  });

  // -------------------------------------------------------------
  // FULL SCREEN LIGHTBOX (Clicking Preview in Drawer or Card)
  // -------------------------------------------------------------
  function openFullScreen(item) {
    if (!item) return;
    state.lightboxZoom = 1.0;
    el.lightboxImg.style.transform = 'scale(1)';
    el.lightboxImg.src = apiUrl(`/api/image/${encodeURIComponent(item.filename)}`);
    el.lightboxTitle.textContent = item.filename;

    const pct = Math.round((item.final ?? item.clip ?? 0) * 100);
    el.lightboxScore.textContent = `${pct}% Match`;

    const cId = item.cluster ?? -1;
    el.lightboxClusterBadge.textContent = cId === -1 ? 'Noise' : `Cluster ${cId}`;
    el.lightboxClusterBadge.style.background = item.cluster_color || '#4cc9f0';

    el.lightboxPath.textContent = item.path || item.filename;
    el.lightboxDims.textContent = 'Loading dimensions...';

    el.lightboxImg.onload = () => {
      el.lightboxDims.textContent = `${el.lightboxImg.naturalWidth} × ${el.lightboxImg.naturalHeight} px`;
    };

    el.modalLightbox.classList.add('open');
  }

  function closeFullScreen() {
    el.modalLightbox.classList.remove('open');
    state.lightboxZoom = 1.0;
    if (el.lightboxImg) el.lightboxImg.style.transform = 'scale(1)';
  }

  function updateZoom(delta) {
    state.lightboxZoom = Math.max(0.5, Math.min(4.0, state.lightboxZoom + delta));
    if (el.lightboxImg) el.lightboxImg.style.transform = `scale(${state.lightboxZoom.toFixed(2)})`;
  }

  if (el.drawerPreviewWrap) {
    el.drawerPreviewWrap.addEventListener('click', () => {
      if (state.selectedItem) {
        openFullScreen(state.selectedItem);
      }
    });
  }

  if (el.closeLightboxBtn) {
    el.closeLightboxBtn.addEventListener('click', closeFullScreen);
  }

  if (el.lightboxZoomIn) {
    el.lightboxZoomIn.addEventListener('click', () => updateZoom(0.25));
  }
  if (el.lightboxZoomOut) {
    el.lightboxZoomOut.addEventListener('click', () => updateZoom(-0.25));
  }
  if (el.lightboxZoomReset) {
    el.lightboxZoomReset.addEventListener('click', () => {
      state.lightboxZoom = 1.0;
      if (el.lightboxImg) el.lightboxImg.style.transform = 'scale(1)';
    });
  }

  // -------------------------------------------------------------
  // IMAGE DELETION WITH CONFIRMATION POP-UP
  // -------------------------------------------------------------
  state.itemToDelete = null;

  function openDeleteModal(item) {
    if (!item) return;
    state.itemToDelete = item;
    if (el.deleteConfirmThumb) {
      el.deleteConfirmThumb.src = apiUrl(`/api/image/${encodeURIComponent(item.filename)}`);
    }
    if (el.deleteConfirmFilename) {
      el.deleteConfirmFilename.textContent = item.filename;
    }
    if (el.modalDeleteConfirm) {
      el.modalDeleteConfirm.classList.add('open');
    }
  }

  function closeDeleteModal() {
    state.itemToDelete = null;
    if (el.modalDeleteConfirm) {
      el.modalDeleteConfirm.classList.remove('open');
    }
  }

  if (el.drawerDeleteBtn) {
    el.drawerDeleteBtn.addEventListener('click', () => {
      if (state.selectedItem) {
        openDeleteModal(state.selectedItem);
      }
    });
  }

  if (el.deleteCancelBtn) el.deleteCancelBtn.addEventListener('click', closeDeleteModal);
  if (el.deleteCancelX) el.deleteCancelX.addEventListener('click', closeDeleteModal);

  if (el.deleteConfirmBtn) {
    el.deleteConfirmBtn.addEventListener('click', async () => {
      const item = state.itemToDelete;
      if (!item) return;
      el.deleteConfirmBtn.disabled = true;
      el.deleteConfirmBtn.textContent = 'Deleting...';
      try {
        const resp = await fetch(apiUrl(`/api/image/${encodeURIComponent(item.filename)}`), {
          method: 'DELETE',
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({}));
          throw new Error(err.detail || 'Failed to delete image');
        }

        // Close modal and drawer
        closeDeleteModal();
        if (state.selectedItem && state.selectedItem.filename === item.filename) {
          state.selectedItem = null;
          el.drawer.classList.remove('open');
        }

        // Remove from local state
        state.allImages = state.allImages.filter(x => x.filename !== item.filename);
        state.displayedImages = state.displayedImages.filter(x => x.filename !== item.filename);

        // Update stats & cluster legend
        if (el.statTotal) el.statTotal.textContent = state.allImages.length;
        buildClusterPills();
        if (state.activeSearch) {
          renderResultsDock(state.displayedImages);
        }

        // Re-render UI immediately
        updateAllViews();

        fetch(apiUrl('/api/status')).then(r => r.ok ? r.json() : null).then(s => {
          if (s) updateStats(s);
        }).catch(() => {});

        showToast(`Image "${item.filename}" permanently deleted.`);
      } catch (err) {
        showToast(`Could not delete image: ${err.message}`);
      } finally {
        el.deleteConfirmBtn.disabled = false;
        el.deleteConfirmBtn.textContent = 'Confirm Delete';
      }
    });
  }

  if (el.lightboxViewport) {
    el.lightboxViewport.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.15 : -0.15;
      updateZoom(delta);
    }, { passive: false });
  }

  if (el.modalLightbox) {
    el.modalLightbox.addEventListener('click', (e) => {
      if (e.target === el.modalLightbox || e.target === el.lightboxViewport) {
        closeFullScreen();
      }
    });
  }

  // -------------------------------------------------------------
  // AI PRESET BUTTONS
  // -------------------------------------------------------------
  function setPreset(preset) {
    el.presetPills.forEach(p => p.classList.toggle('active', p.dataset.preset === preset));

    if (preset === 'auto') {
      state.autoWeights = true;
      el.deciderLabel.textContent = 'Auto Balancing';
      el.deciderReason.textContent = '(Dynamic query-adaptive decider)';
    } else {
      state.autoWeights = false;
      if (preset === 'semantic') {
        applyWeightsUI(0.75, 0.15, 0.10, '🧠 Semantic Focus', 'CLIP visual semantic weighting');
      } else if (preset === 'ocr') {
        applyWeightsUI(0.25, 0.65, 0.10, '📝 Text & OCR Focus', 'RapidOCR in-image text weighting');
      } else if (preset === 'colour') {
        applyWeightsUI(0.20, 0.05, 0.75, '🎨 Colour Harmony', 'Dominant colour palette weighting');
      } else if (preset === 'balanced') {
        applyWeightsUI(0.50, 0.30, 0.20, '⚖️ Balanced Hybrid', 'Even split across all features');
      }
    }

    if (el.searchInput.value.trim()) {
      performHybridSearch();
    }
  }

  function applyWeightsUI(clip, ocr, col, label, reason) {
    state.weights.clip = clip;
    state.weights.ocr = ocr;
    state.weights.colour = col;

    el.weightClipSlider.value = Math.round(clip * 100);
    el.weightOcrSlider.value = Math.round(ocr * 100);
    el.weightColourSlider.value = Math.round(col * 100);

    el.weightClipVal.textContent = `${Math.round(clip * 100)}%`;
    el.weightOcrVal.textContent = `${Math.round(ocr * 100)}%`;
    el.weightColourVal.textContent = `${Math.round(col * 100)}%`;

    el.deciderLabel.textContent = label;
    el.deciderReason.textContent = `(${reason})`;
  }

  el.presetPills.forEach(btn => {
    btn.addEventListener('click', () => setPreset(btn.dataset.preset));
  });

  // -------------------------------------------------------------
  // HYBRID SEARCH
  // -------------------------------------------------------------
  async function performHybridSearch() {
    hideSearchSuggestions();
    const query = el.searchInput.value.trim();
    if (!query) {
      clearSearch();
      return;
    }

    el.searchClearBtn.style.display = 'flex';
    if (el.searchBtn) {
      el.searchBtn.innerHTML = '<span style="display:inline-block;width:12px;height:12px;border:2px solid currentColor;border-top-color:transparent;border-radius:50%;animation:spin 0.8s linear infinite;"></span>';
      el.searchBtn.disabled = true;
    }

    try {
      const res = await fetch(apiUrl('/api/search/hybrid'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          clip_weight: state.autoWeights ? null : state.weights.clip,
          ocr_weight: state.autoWeights ? null : state.weights.ocr,
          colour_weight: state.autoWeights ? null : state.weights.colour,
          auto_weights: state.autoWeights,
          cluster_filter: state.activeClusterFilter,
          top_k: 40,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      state.displayedImages = data.results || [];
      state.currentMatchIndex = 0;
      state.activeSearch = {
        type: 'text',
        query,
        timestamp: Date.now(),
      };

      // Update AI Recommendation Display
      if (data.recommendation) {
        const rec = data.recommendation;
        el.deciderLabel.textContent = rec.label || 'Active';
        el.deciderReason.textContent = `(${rec.reason || 'Auto-balanced'})`;

        if (state.autoWeights) {
          applyWeightsUI(rec.clip, rec.ocr, rec.colour, rec.label, rec.reason);
        }
      }

      updateAllViews();
      renderQueryInsights(data.detected_words, data.detected_colours);
      renderResultsDock(data.results);

      if (data.results.length > 0) {
        const topItem = data.results[0];
        selectItem(topItem);

        // Update 3D spotlight HUD & fly camera
        updateSpotlightHUD(topItem, data.results.length);
        if (state.activeView === 'galaxy3d') {
          galaxy3d.flyToItem(topItem);
        } else if (state.activeView === 'galaxy2d') {
          galaxy2d.focusItem(topItem);
        }
      } else {
        hideSpotlightHUD();
      }

      showToast(`Found ${data.total_results} matching images.`);
    } catch (err) {
      console.error('Search failed:', err);
      showToast('Search error. See console for details.');
    } finally {
      if (el.searchBtn) {
        el.searchBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg> Search`;
        el.searchBtn.disabled = false;
      }
    }
  }

  function updateSpotlightHUD(item, total) {
    if (el.spotlight3dHud) {
      el.spotlight3dTitle.textContent = item.filename;
      el.spotlight3dScore.textContent = `${Math.round((item.final || 0) * 100)}% match`;
      el.spotlight3dHud.style.display = 'flex';
    }
    if (el.spotlight2dHud) {
      el.spotlight2dTitle.textContent = item.filename;
      el.spotlight2dScore.textContent = `${Math.round((item.final || 0) * 100)}% match`;
      el.spotlight2dHud.style.display = 'flex';
    }
  }

  function hideSpotlightHUD() {
    if (el.spotlight3dHud) el.spotlight3dHud.style.display = 'none';
    if (el.spotlight2dHud) el.spotlight2dHud.style.display = 'none';
  }

  // 3D / 2D Spotlight Navigator Click Handlers
  if (el.spotlight3dNext) {
    el.spotlight3dNext.addEventListener('click', () => {
      if (!state.displayedImages.length) return;
      state.currentMatchIndex = (state.currentMatchIndex + 1) % state.displayedImages.length;
      const target = state.displayedImages[state.currentMatchIndex];
      selectItem(target);
      updateSpotlightHUD(target, state.displayedImages.length);
      galaxy3d.flyToItem(target);
    });
  }

  if (el.spotlight3dPrev) {
    el.spotlight3dPrev.addEventListener('click', () => {
      if (!state.displayedImages.length) return;
      state.currentMatchIndex = (state.currentMatchIndex - 1 + state.displayedImages.length) % state.displayedImages.length;
      const target = state.displayedImages[state.currentMatchIndex];
      selectItem(target);
      updateSpotlightHUD(target, state.displayedImages.length);
      galaxy3d.flyToItem(target);
    });
  }

  if (el.spotlight2dNext) {
    el.spotlight2dNext.addEventListener('click', () => {
      if (!state.displayedImages.length) return;
      state.currentMatchIndex = (state.currentMatchIndex + 1) % state.displayedImages.length;
      const target = state.displayedImages[state.currentMatchIndex];
      selectItem(target);
      updateSpotlightHUD(target, state.displayedImages.length);
      galaxy2d.focusItem(target);
    });
  }

  function renderQueryInsights(words, colours) {
    const container = el.queryInsights;
    if (!container) return;
    container.innerHTML = '';
    if (!words.length && !colours.length) {
      container.style.display = 'none';
      return;
    }
    container.style.display = 'flex';
    container.innerHTML = '<span style="font-weight:700">Insights:</span>';

    words.forEach(w => {
      const tag = document.createElement('span');
      tag.className = 'insight-tag';
      tag.textContent = `Text: ${w}`;
      container.appendChild(tag);
    });

    colours.forEach(c => {
      const tag = document.createElement('span');
      tag.className = 'insight-tag';
      tag.style.borderColor = 'var(--accent-pink)';
      tag.style.color = 'var(--accent-pink)';
      tag.textContent = `Color: ${c}`;
      container.appendChild(tag);
    });
  }

  function clearSearch() {
    el.searchInput.value = '';
    el.searchClearBtn.style.display = 'none';
    if (el.queryInsights) el.queryInsights.style.display = 'none';
    hideSpotlightHUD();
    renderResultsDock([]);
    state.activeSearch = null;
    if (el.feedbackCard) el.feedbackCard.style.display = 'none';
    deselectItem();
    dismissTestProbe();
    renderSmartVocabChips('');
    filterByCluster(state.activeClusterFilter);
  }

  el.searchInput.addEventListener('input', () => {
    const val = el.searchInput.value;
    el.searchClearBtn.style.display = val ? 'flex' : 'none';
    renderSmartVocabChips(val);
  });

  el.searchInput.addEventListener('keydown', e => {
    const box = el.searchSuggestions;
    const items = box && box.style.display !== 'none'
      ? Array.from(box.querySelectorAll('.search-suggestion-item'))
      : [];

    if (items.length && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      e.preventDefault();
      if (e.key === 'ArrowDown') {
        activeSuggestionIdx = (activeSuggestionIdx + 1) % items.length;
      } else {
        activeSuggestionIdx = (activeSuggestionIdx - 1 + items.length) % items.length;
      }
      items.forEach((item, idx) => item.classList.toggle('active', idx === activeSuggestionIdx));
      if (items[activeSuggestionIdx]) {
        items[activeSuggestionIdx].scrollIntoView({ block: 'nearest' });
      }
      return;
    }

    if (e.key === 'Escape') {
      hideSearchSuggestions();
      return;
    }

    if (e.key === 'Enter') {
      if (items.length && activeSuggestionIdx >= 0 && items[activeSuggestionIdx]) {
        e.preventDefault();
        el.searchInput.value = items[activeSuggestionIdx].dataset.term;
      }
      hideSearchSuggestions();
      performHybridSearch();
    }
  });

  el.searchInput.addEventListener('blur', () => {
    setTimeout(hideSearchSuggestions, 150);
  });

  if (el.searchBtn) el.searchBtn.addEventListener('click', performHybridSearch);
  el.searchClearBtn.addEventListener('click', clearSearch);

  // Manual Slider Adjustments
  function onSliderChange() {
    state.autoWeights = false;
    el.presetPills.forEach(p => p.classList.remove('active'));

    state.weights.clip = parseFloat(el.weightClipSlider.value) / 100;
    state.weights.ocr = parseFloat(el.weightOcrSlider.value) / 100;
    state.weights.colour = parseFloat(el.weightColourSlider.value) / 100;

    el.weightClipVal.textContent = `${Math.round(state.weights.clip * 100)}%`;
    el.weightOcrVal.textContent = `${Math.round(state.weights.ocr * 100)}%`;
    el.weightColourVal.textContent = `${Math.round(state.weights.colour * 100)}%`;

    el.deciderLabel.textContent = 'Custom Manual';
    el.deciderReason.textContent = '(Adjusted via sliders)';

    if (el.searchInput.value.trim()) {
      clearTimeout(state.searchDebounceTimer);
      state.searchDebounceTimer = setTimeout(performHybridSearch, 300);
    }
  }

  el.weightClipSlider.addEventListener('input', onSliderChange);
  el.weightOcrSlider.addEventListener('input', onSliderChange);
  el.weightColourSlider.addEventListener('input', onSliderChange);

  // -------------------------------------------------------------
  // COLOR & SIMILARITY SEARCH
  // -------------------------------------------------------------
  async function searchByColor(hexCode) {
    try {
      const res = await fetch(apiUrl('/api/search/color'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hex: hexCode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      state.activeSearch = null;
      state.displayedImages = data.results || [];
      updateAllViews();
      renderResultsDock(state.displayedImages);
      if (state.displayedImages.length > 0) {
        selectItem(state.displayedImages[0]);
        updateSpotlightHUD(state.displayedImages[0], state.displayedImages.length);
        if (state.activeView === 'galaxy3d') {
          galaxy3d.flyToItem(state.displayedImages[0]);
        } else if (state.activeView === 'galaxy2d') {
          galaxy2d.focusItem(state.displayedImages[0]);
        }
      }
      showToast(`Showing images matching color ${hexCode}`);
    } catch (err) {
      console.error('Color search failed:', err);
      showToast(`Color search failed: ${err.message}`);
    }
  }

  async function searchSimilar(filename) {
    try {
      const res = await fetch(apiUrl('/api/search/similar'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      state.activeSearch = null;
      state.displayedImages = data.results || [];
      updateAllViews();
      renderResultsDock(state.displayedImages);
      if (state.displayedImages.length > 0) {
        selectItem(state.displayedImages[0]);
        updateSpotlightHUD(state.displayedImages[0], state.displayedImages.length);
      } else {
        hideSpotlightHUD();
      }
      showToast(`Showing nearest visual neighbors for ${filename}`);
    } catch (err) {
      console.error('Similar search failed:', err);
      showToast(`Similar search failed: ${err.message}`);
    }
  }

  // -------------------------------------------------------------
  // SKETCH STUDIO INTEGRATION
  // -------------------------------------------------------------
  el.btnOpenSketch.addEventListener('click', () => {
    el.modalSketch.classList.add('open');
    sketchStudio.initCanvas();
  });

  el.closeSketchBtn.addEventListener('click', () => {
    el.modalSketch.classList.remove('open');
  });

  el.btnClearSketch.addEventListener('click', () => {
    sketchStudio.clear();
  });

  const btnUploadSketch = document.getElementById('btn-upload-sketch-file');
  const inputUploadSketch = document.getElementById('sketch-file-input');
  if (btnUploadSketch && inputUploadSketch) {
    btnUploadSketch.addEventListener('click', () => {
      inputUploadSketch.click();
    });
    inputUploadSketch.addEventListener('change', e => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        sketchStudio.loadImageFile(file);
        showToast(`Loaded ${file.name} into sketch canvas`);
      }
      e.target.value = '';
    });
  }

  el.toolPen.addEventListener('click', () => {
    sketchStudio.setTool('pen');
    el.toolPen.classList.add('active');
    if (el.toolEraser) el.toolEraser.classList.remove('active');
    if (el.toolBucket) el.toolBucket.classList.remove('active');
  });

  if (el.toolBucket) {
    el.toolBucket.addEventListener('click', () => {
      sketchStudio.setTool('bucket');
      el.toolBucket.classList.add('active');
      el.toolPen.classList.remove('active');
      if (el.toolEraser) el.toolEraser.classList.remove('active');
    });
  }

  el.toolEraser.addEventListener('click', () => {
    sketchStudio.setTool('eraser');
    el.toolEraser.classList.add('active');
    el.toolPen.classList.remove('active');
    if (el.toolBucket) el.toolBucket.classList.remove('active');
  });

  if (el.btnUndoSketch) {
    el.btnUndoSketch.addEventListener('click', () => {
      sketchStudio.undo();
    });
  }

  if (el.btnRedoSketch) {
    el.btnRedoSketch.addEventListener('click', () => {
      sketchStudio.redo();
    });
  }

  // Multi-Color Palette Selection
  const colorSwatches = document.querySelectorAll('.color-swatch');
  const customColorInput = document.getElementById('sketch-custom-color');
  const customColorWrapper = document.querySelector('.color-picker-wrapper');

  colorSwatches.forEach(swatch => {
    swatch.addEventListener('click', () => {
      colorSwatches.forEach(s => s.classList.remove('active'));
      if (customColorWrapper) customColorWrapper.classList.remove('active');
      swatch.classList.add('active');
      const color = swatch.dataset.color;
      sketchStudio.setBrushColor(color);
      if (customColorInput) customColorInput.value = color;
    });
  });

  if (customColorInput) {
    const handleCustomColor = e => {
      const color = e.target.value;
      colorSwatches.forEach(s => s.classList.remove('active'));
      if (customColorWrapper) customColorWrapper.classList.add('active');
      sketchStudio.setBrushColor(color);
    };
    customColorInput.addEventListener('input', handleCustomColor);
    customColorInput.addEventListener('change', handleCustomColor);
  }

  document.querySelectorAll('.brush-size-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.brush-size-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      sketchStudio.setBrushSize(parseInt(btn.dataset.size));
    });
  });

  el.btnSearchSketch.addEventListener('click', async () => {
    const dataUrl = sketchStudio.toDataURL();
    const hintEl = document.getElementById('sketch-text-hint');
    const textHint = hintEl ? hintEl.value.trim() : '';
    const isCanvas = sketchStudio.hasDrawnOverUpload || !sketchStudio.hasUploadedImage;
    el.btnSearchSketch.textContent = 'Analyzing sketch…';
    try {
      const res = await fetch(apiUrl('/api/search/sketch'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sketch_data: dataUrl,
          text_hint: textHint,
          is_canvas_sketch: isCanvas,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      state.activeSearch = {
        type: 'sketch',
        query: textHint || 'sketch',
        sketchData: dataUrl,
        textHint: textHint,
        timestamp: Date.now(),
      };

      el.modalSketch.classList.remove('open');
      state.displayedImages = data.results;
      updateAllViews();
      renderResultsDock(data.results);
      if (data.results.length > 0) {
        selectItem(data.results[0]);
        updateSpotlightHUD(data.results[0], data.results.length);
        if (state.activeView === 'galaxy3d') {
          galaxy3d.flyToItem(data.results[0]);
        } else if (state.activeView === 'galaxy2d') {
          galaxy2d.focusItem(data.results[0]);
        }
      }
      showToast(`Sketch search complete: ${data.total_results} matches found.`);
    } catch (err) {
      console.error('Sketch search error:', err);
      showToast('Sketch search failed.');
    } finally {
      el.btnSearchSketch.textContent = 'Search Galaxy by Sketch';
    }
  });

  // -------------------------------------------------------------
  // DRAG AND DROP INSTANT IMAGE SEARCH & TEST PROBE
  // -------------------------------------------------------------
  const dropZone = document.getElementById('galaxy-drop-zone');
  const probeHud = document.getElementById('probe-telemetry-hud');
  const probeThumb = document.getElementById('probe-hud-thumb');
  const probeFilename = document.getElementById('probe-hud-filename');
  const probeCluster = document.getElementById('probe-hud-cluster');
  const probeNeighbor = document.getElementById('probe-hud-neighbor');
  const probeSim = document.getElementById('probe-hud-sim');
  const btnDismissProbe = document.getElementById('btn-dismiss-probe');

  let activeProbeData = null;

  function dismissTestProbe() {
    activeProbeData = null;
    if (probeHud) probeHud.style.display = 'none';
    if (galaxy3d && galaxy3d.clearTestProbe) galaxy3d.clearTestProbe();
    if (galaxy2d && galaxy2d.clearTestProbe) galaxy2d.clearTestProbe();
    deselectItem();
    if (state.activeSearch && state.activeSearch.type === 'image_probe') {
      state.activeSearch = null;
      filterByCluster(state.activeClusterFilter);
    }
  }

  if (btnDismissProbe) {
    btnDismissProbe.addEventListener('click', (e) => {
      e.stopPropagation();
      dismissTestProbe();
    });
  }

  const btnBrowseProbeFile = document.getElementById('btn-browse-probe-file');
  if (btnBrowseProbeFile) {
    btnBrowseProbeFile.addEventListener('click', (e) => {
      e.stopPropagation();
      const probeInput = document.getElementById('probe-file-input');
      if (probeInput) probeInput.click();
    });
  }

  if (dropZone) {
    dropZone.addEventListener('click', () => {
      const probeInput = document.getElementById('probe-file-input');
      if (probeInput) probeInput.click();
    });
  }

  // Window drag events to show the high-tech drop zone overlay
  let dragCounter = 0;

  function isFileDrag(e) {
    if (!e.dataTransfer) return false;
    const types = Array.from(e.dataTransfer.types || []);
    return types.includes('Files') || types.includes('application/x-moz-file');
  }

  function handleDragOver(e) {
    e.preventDefault();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = 'copy';
    }
  }

  window.addEventListener('dragenter', e => {
    if (isFileDrag(e)) {
      dragCounter++;
      if (['galaxy3d', 'galaxy2d', 'grid'].includes(state.activeView)) {
        if (dropZone) dropZone.classList.add('active');
      }
    }
  });

  window.addEventListener('dragleave', e => {
    dragCounter--;
    if (dragCounter <= 0) {
      dragCounter = 0;
      if (dropZone) dropZone.classList.remove('active');
    }
  });

  window.addEventListener('dragover', handleDragOver);
  if (dropZone) {
    dropZone.addEventListener('dragover', handleDragOver);
  }

  async function handleDroppedFiles(e) {
    e.preventDefault();
    e.stopPropagation();
    dragCounter = 0;
    if (dropZone) dropZone.classList.remove('active');

    // If ingestion modal is open, let its local dropzone handle it
    if (el.modalAdd && el.modalAdd.classList.contains('open')) {
      return;
    }

    const dt = e.dataTransfer;
    const files = dt ? dt.files : null;
    if (!files || !files.length) return;

    const file = files[0];
    const isImage = (file.type && file.type.startsWith('image/')) ||
                    /\.(jpe?g|png|webp|gif|bmp|tiff?|avif|ico)$/i.test(file.name || '');
    if (!isImage) {
      showToast('⚠️ Please drop an image file (PNG, JPG, WEBP, etc.)');
      return;
    }

    await handleImageFileDrop(file);
  }

  window.addEventListener('drop', handleDroppedFiles);
  if (dropZone) {
    dropZone.addEventListener('drop', handleDroppedFiles);
  }

  function compressImageForProbe(file, maxDim = 768) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error('Failed to read image file'));
      reader.onload = evt => {
        const rawDataUrl = evt.target.result;
        const img = new Image();
        img.onload = () => {
          try {
            let w = img.naturalWidth || img.width;
            let h = img.naturalHeight || img.height;
            if (w > maxDim || h > maxDim) {
              const scale = Math.min(maxDim / w, maxDim / h);
              w = Math.max(1, Math.round(w * scale));
              h = Math.max(1, Math.round(h * scale));
            }
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, w, h);
            ctx.drawImage(img, 0, 0, w, h);
            resolve(canvas.toDataURL('image/jpeg', 0.88));
          } catch (e) {
            resolve(rawDataUrl);
          }
        };
        img.onerror = () => resolve(rawDataUrl);
        img.src = rawDataUrl;
      };
      reader.readAsDataURL(file);
    });
  }

  async function handleImageFileDrop(file) {
    showToast(`🛰️ Scanning ${file.name} — computing CLIP visual embedding...`, 4000);
    try {
      const dataUrl = await compressImageForProbe(file, 768);
      const res = await fetch(apiUrl('/api/search/image_probe'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_data: dataUrl,
          filename: file.name,
          top_k: 15
        })
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}: ${res.statusText}` }));
        showToast(`Image probe failed: ${err.detail || 'Server error'}`);
        return;
      }

      const data = await res.json();
      const probe = data.probe;
      activeProbeData = probe;

      // 1. Automatically switch to 3D Galaxy view
      setView('galaxy3d');

      // 2. Display results in views
      state.displayedImages = data.results;
      state.activeSearch = {
        type: 'image_probe',
        query: `Probe: ${file.name}`,
        timestamp: Date.now()
      };
      updateAllViews();
      renderResultsDock(data.results);

      // 3. Project glowing test probe in 3D Galaxy & 2D Star Map
      if (galaxy3d && galaxy3d.setTestProbe) {
        galaxy3d.setTestProbe(probe, data.results);
      }
      if (galaxy2d && galaxy2d.setTestProbe) {
        galaxy2d.setTestProbe(probe, data.results);
      }

      // 4. Open right inspector popup for nearest neighbor (like usual search)
      if (data.results && data.results.length > 0) {
        const topNeighbor = data.results[0];
        selectItem(topNeighbor);
        updateSpotlightHUD(topNeighbor, data.results.length);
      }

      // Update Probe Telemetry HUD
      if (probeHud) {
        if (probeThumb) probeThumb.src = probe.thumbnail || dataUrl;
        if (probeFilename) probeFilename.textContent = probe.filename || file.name;
        if (probeCluster) {
          probeCluster.textContent = probe.predicted_cluster === -1 ? 'Outlier / Noise' : `Cluster ${probe.predicted_cluster}`;
          probeCluster.style.color = probe.predicted_cluster_color || '#ffd166';
        }
        if (probeNeighbor && data.results.length > 0) {
          probeNeighbor.textContent = data.results[0].filename;
        }
        if (probeSim && data.results.length > 0) {
          probeSim.textContent = `${Math.round(data.results[0].final * 100)}% match`;
        }
        probeHud.style.display = 'flex';
      }

      showToast(`✨ Probe landed near Cluster ${probe.predicted_cluster}! Top match: ${data.results[0]?.filename}`);
    } catch (err) {
      console.error('Image probe error:', err);
      showToast('Image probe failed. Check console for details.');
    }
  }

  // -------------------------------------------------------------
  // INTERACTIVE DEMO PRESENTATION TOUR & BENCHMARK MODAL
  // -------------------------------------------------------------
  if (el.btnStartTour) {
    el.btnStartTour.addEventListener('click', () => {
      const morePane = document.getElementById('more-menu-pane');
      if (morePane) morePane.classList.remove('open');
      if (window.demoTour) {
        window.demoTour.startTour();
      }
    });
  }

  const btnTourBenchmark = document.getElementById('btn-tour-benchmark');
  const modalBenchmark = document.getElementById('modal-benchmark');
  const closeBenchmarkBtn = document.getElementById('close-benchmark-btn');
  const btnDownloadBenchmarkPdf = document.getElementById('btn-download-benchmark-pdf');

  function openBenchmarkModal() {
    if (!modalBenchmark) return;
    modalBenchmark.style.display = 'flex';
    fetch(apiUrl('/api/benchmark'))
      .then(res => res.json())
      .then(data => {
        if (!data || data.status === 'not_run') return;
        
        // Update KPIs
        const faiss100k = data.faiss_scaling?.['100000'];
        if (faiss100k) {
          const elF100k = document.getElementById('bm-faiss-100k');
          if (elF100k) elF100k.textContent = `${faiss100k.mean_latency_ms.toFixed(2)} ms`;
        }
        const qi = data.quantization_and_inference;
        if (qi) {
          const elSp = document.getElementById('bm-speedup');
          if (elSp) elSp.textContent = `${qi.speedup_factor}×`;
          const elFid = document.getElementById('bm-fidelity');
          if (elFid) elFid.textContent = qi.cosine_similarity_fidelity;
        }
        const mp = data.multimodal_pipeline_latency;
        if (mp) {
          const elHy = document.getElementById('bm-hybrid');
          if (elHy) elHy.textContent = `${Math.round(mp.hybrid_search_ms)} ms`;
        }

        // Populate table if present
        const tbody = document.getElementById('bm-faiss-tbody');
        if (tbody && data.faiss_scaling) {
          tbody.innerHTML = '';
          const sizes = Object.keys(data.faiss_scaling).sort((a,b) => Number(a) - Number(b));
          sizes.forEach(size => {
            const row = data.faiss_scaling[size];
            const tr = document.createElement('tr');
            tr.style.borderBottom = '1px solid rgba(255,255,255,0.05)';
            if (size === '100000') tr.style.background = 'rgba(0,245,212,0.05)';
            tr.innerHTML = `
              <td style="padding:8px 14px; text-align:left; font-weight:bold; color:${size === '100000' ? '#00f5d4' : '#fff'};">${Number(size).toLocaleString()}</td>
              <td style="padding:8px 14px;">${row.build_time_ms.toFixed(2)} ms</td>
              <td style="padding:8px 14px; color:#00f5d4;">${row.mean_latency_ms.toFixed(3)} ms</td>
              <td style="padding:8px 14px;">${row.p50_latency_ms.toFixed(3)} ms</td>
              <td style="padding:8px 14px;">${row.p95_latency_ms.toFixed(3)} ms</td>
              <td style="padding:8px 14px;">${row.p99_latency_ms.toFixed(3)} ms</td>
              <td style="padding:8px 14px; color:#ffd166; font-weight:bold;">${Math.round(row.qps).toLocaleString()}</td>
              <td style="padding:8px 14px;">${row.memory_mb.toFixed(2)} MB</td>
            `;
            tbody.appendChild(tr);
          });
        }
      })
      .catch(err => console.warn('Could not load live benchmark API:', err));
  }

  function closeBenchmarkModal() {
    if (modalBenchmark) modalBenchmark.style.display = 'none';
  }

  if (btnTourBenchmark) {
    btnTourBenchmark.addEventListener('click', () => {
      const morePane = document.getElementById('more-menu-pane');
      if (morePane) morePane.classList.remove('open');
      openBenchmarkModal();
    });
  }
  if (closeBenchmarkBtn) {
    closeBenchmarkBtn.addEventListener('click', closeBenchmarkModal);
  }
  if (btnDownloadBenchmarkPdf) {
    btnDownloadBenchmarkPdf.addEventListener('click', () => {
      window.open(apiUrl('/api/benchmark/pdf'), '_blank');
    });
  }
  if (modalBenchmark) {
    modalBenchmark.addEventListener('click', (e) => {
      if (e.target === modalBenchmark) closeBenchmarkModal();
    });
  }

  // Probe file input change listener
  const probeFileInput = document.getElementById('probe-file-input');
  if (probeFileInput) {
    probeFileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length) {
        handleImageFileDrop(e.target.files[0]);
      }
      e.target.value = '';
    });
  }

  // -------------------------------------------------------------
  // INGESTION & INDEXING PIPELINE MODAL
  // -------------------------------------------------------------
  el.btnOpenAdd.addEventListener('click', () => {
    el.modalAdd.classList.add('open');
  });

  el.closeAddBtn.addEventListener('click', () => {
    el.modalAdd.classList.remove('open');
  });

  el.tabUploadFiles.addEventListener('click', () => {
    el.tabUploadFiles.classList.add('active');
    el.tabScanDir.classList.remove('active');
    el.bodyUploadFiles.style.display = 'block';
    el.bodyScanDir.style.display = 'none';
  });

  el.tabScanDir.addEventListener('click', () => {
    el.tabScanDir.classList.add('active');
    el.tabUploadFiles.classList.remove('active');
    el.bodyScanDir.style.display = 'block';
    el.bodyUploadFiles.style.display = 'none';
  });

  el.dropzone.addEventListener('click', () => el.fileInput.click());
  el.dropzone.addEventListener('dragover', e => {
    e.preventDefault();
    el.dropzone.classList.add('dragover');
  });
  el.dropzone.addEventListener('dragleave', () => {
    el.dropzone.classList.remove('dragover');
  });
  el.dropzone.addEventListener('drop', e => {
    e.preventDefault();
    el.dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });
  el.fileInput.addEventListener('change', e => {
    if (e.target.files.length) {
      uploadFiles(e.target.files);
    }
    e.target.value = '';
  });

  let activePollTimer = null;

  function stopProgressTracker() {
    if (activePollTimer) {
      clearInterval(activePollTimer);
      activePollTimer = null;
    }
  }

  async function uploadFiles(files) {
    startProgressTracker();
    try {
      const fileItems = [];
      for (const f of files) {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = ev => resolve(ev.target.result);
          reader.onerror = reject;
          reader.readAsDataURL(f);
        });
        fileItems.push({ filename: f.name, data: dataUrl });
      }

      const res = await fetch(apiUrl('/api/index/upload'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ files: fileItems }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      showToast(data.message);
    } catch (err) {
      console.error('Upload failed:', err);
      stopProgressTracker();
      if (el.progressContainer) el.progressContainer.style.display = 'none';
      showToast(`File upload failed: ${err.message}`);
    }
  }

  if (el.btnBrowseDir) {
    el.btnBrowseDir.addEventListener('click', async () => {
      try {
        showToast('Opening folder selection dialog...');
        const res = await fetch(apiUrl('/api/browse/folder'), { method: 'POST' });
        const data = await res.json();
        if (data.status === 'ok' && data.directory) {
          el.dirInput.value = data.directory;
          showToast(`Selected folder: ${data.directory}`);
        } else if (data.status === 'error') {
          showToast(`Folder picker notice: ${data.message}`);
        }
      } catch (err) {
        console.error('Browse folder failed:', err);
        showToast('Could not open folder picker.');
      }
    });
  }

  el.btnScanDir.addEventListener('click', async () => {
    const dirPath = el.dirInput.value.trim();
    if (!dirPath) {
      showToast('Please enter a directory path.');
      return;
    }

    startProgressTracker();
    try {
      const res = await fetch(apiUrl('/api/index/directory'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory_path: dirPath }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      if (data.images_found === 0) {
        stopProgressTracker();
        if (el.progressContainer) el.progressContainer.style.display = 'none';
      }
      showToast(data.message);
    } catch (err) {
      console.error('Directory index failed:', err);
      stopProgressTracker();
      if (el.progressContainer) el.progressContainer.style.display = 'none';
      showToast('Could not index directory: ' + err.message);
    }
  });

  function startProgressTracker() {
    stopProgressTracker();
    el.progressContainer.style.display = 'flex';
    activePollTimer = setInterval(async () => {
      try {
        const res = await fetch(apiUrl('/api/index/status'));
        if (!res.ok) return;
        const s = await res.json();

        el.progressFill.style.width = `${s.progress}%`;
        el.progressPercent.textContent = `${s.progress}%`;
        el.progressStep.textContent = s.message;

        if (s.logs && s.logs.length) {
          el.progressLogs.innerHTML = s.logs
            .map(l => `<div>[${escapeHtml(l.time)}] ${escapeHtml(l.message)}</div>`)
            .join('');
          el.progressLogs.scrollTop = el.progressLogs.scrollHeight;
        }

        if (s.status === 'idle' && s.progress === 100) {
          stopProgressTracker();
          showToast('Indexing completed! Reloading galaxy…');
          setTimeout(() => {
            loadInitialData();
            el.modalAdd.classList.remove('open');
            el.progressContainer.style.display = 'none';
          }, 1500);
        }
      } catch (e) {
        console.error('Error polling status:', e);
      }
    }, 1000);
  }

  // -------------------------------------------------------------
  // RECLUSTER BUTTON
  // -------------------------------------------------------------
  if (el.btnRecluster) {
    el.btnRecluster.addEventListener('click', async () => {
      el.btnRecluster.textContent = 'Re-clustering…';
      try {
        const res = await fetch(apiUrl('/api/recluster'), { method: 'POST' });
        await res.json();
        showToast('Reclustering complete!');
        await loadInitialData();
      } catch (err) {
        console.error('Reclustering failed:', err);
        showToast('Reclustering failed.');
      } finally {
        el.btnRecluster.textContent = '🔄 Recluster';
      }
    });
  }

  // -------------------------------------------------------------
  // 3D HUD & 2D CONTROLS
  // -------------------------------------------------------------
  el.hudReset.addEventListener('click', () => galaxy3d.resetCamera());
  el.hudSpin.addEventListener('click', () => {
    const isSpinning = galaxy3d.toggleAutoRotate();
    el.hudSpin.classList.toggle('active', isSpinning);
  });
  el.hudLines.addEventListener('click', () => {
    const show = galaxy3d.toggleConstellations();
    el.hudLines.classList.toggle('active', show);
  });

  el.mapZoomIn.addEventListener('click', () => galaxy2d.zoomIn());
  el.mapZoomOut.addEventListener('click', () => galaxy2d.zoomOut());
  el.mapFit.addEventListener('click', () => galaxy2d.fitView());

  // -------------------------------------------------------------
  // FLOATING RESULTS DOCK
  // -------------------------------------------------------------
  function renderResultsDock(results) {
    const dock = document.getElementById('results-dock');
    const track = document.getElementById('results-dock-track');
    const countBadge = document.getElementById('results-count-badge');
    if (!dock || !track) return;

    if (!results || !results.length) {
      dock.style.display = 'none';
      return;
    }

    if (countBadge) {
      countBadge.textContent = `${results.length} found`;
    }

    track.innerHTML = '';
    results.slice(0, 30).forEach(item => {
      const card = document.createElement('div');
      card.className = 'result-dock-card' + (state.selectedItem && state.selectedItem.filename === item.filename ? ' active' : '');
      card.dataset.filename = item.filename;
      const pct = Math.round((item.final || 0) * 100);
      const safeName = escapeHtml(item.filename);
      const cLabel = item.cluster === -1 ? 'Noise' : `C${item.cluster}`;
      card.title = safeName;
      card.innerHTML = `
        <img class="result-dock-thumb" src="${apiUrl(`/api/image/${encodeURIComponent(item.filename)}`)}" alt="${safeName}" loading="lazy">
        <div class="result-dock-info">
          <span class="result-dock-score">${pct}%</span>
          <span class="result-dock-cluster" style="font-size:0.65rem;font-weight:600;color:${item.cluster_color || '#70e1d1'}">${cLabel}</span>
        </div>
      `;
      card.addEventListener('click', () => {
        selectItem(item);
        track.querySelectorAll('.result-dock-card').forEach(c => c.classList.remove('active'));
        card.classList.add('active');
        if (state.activeView === 'galaxy3d') {
          galaxy3d.flyToItem(item);
        } else if (state.activeView === 'galaxy2d') {
          galaxy2d.focusItem(item);
        }
      });
      track.appendChild(card);
    });

    dock.style.display = 'flex';
  }

  const btnCloseResultsDock = document.getElementById('btn-close-results-dock');
  if (btnCloseResultsDock) {
    btnCloseResultsDock.addEventListener('click', () => {
      clearSearch();
    });
  }

  // -------------------------------------------------------------
  // KEYBOARD SHORTCUTS & PANEL TOGGLES
  // -------------------------------------------------------------
  window.addEventListener('keydown', e => {
    const activeTag = document.activeElement ? document.activeElement.tagName : '';
    const isEditing = ['INPUT', 'TEXTAREA'].includes(activeTag);

    if ((e.key === '/' || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k')) && !isEditing) {
      e.preventDefault();
      if (el.searchInput) {
        el.searchInput.focus();
        el.searchInput.select();
      }
      return;
    }

    if (e.key === 'Escape') {
      if (el.modalLightbox && el.modalLightbox.classList.contains('open')) {
        closeFullScreen();
        return;
      }
      if (el.modalDeleteConfirm && el.modalDeleteConfirm.classList.contains('open')) {
        closeDeleteModal();
        return;
      }
      if (modalBenchmark && modalBenchmark.style.display === 'flex') {
        closeBenchmarkModal();
        return;
      }
      if (el.modalSketch && el.modalSketch.classList.contains('open')) {
        el.modalSketch.classList.remove('open');
        return;
      }
      if (el.modalAdd && el.modalAdd.classList.contains('open')) {
        el.modalAdd.classList.remove('open');
        return;
      }
      const moreMenuPaneEl = document.getElementById('more-menu-pane');
      if (moreMenuPaneEl && moreMenuPaneEl.classList.contains('open')) {
        moreMenuPaneEl.classList.remove('open');
        return;
      }
      if (el.weightsDrawer && el.weightsDrawer.classList.contains('open')) {
        el.weightsDrawer.classList.remove('open');
        if (el.weightsToggleBtn) {
          el.weightsToggleBtn.classList.remove('active');
          el.weightsToggleBtn.setAttribute('aria-expanded', 'false');
        }
        return;
      }
      deselectItem();
    }
  });

  // More Menu Popover
  const btnMoreMenu = document.getElementById('btn-more-menu');
  const moreMenuPane = document.getElementById('more-menu-pane');
  if (btnMoreMenu && moreMenuPane) {
    btnMoreMenu.addEventListener('click', e => {
      e.stopPropagation();
      const isOpen = moreMenuPane.classList.toggle('open');
      btnMoreMenu.setAttribute('aria-expanded', String(isOpen));
    });
    document.addEventListener('click', e => {
      if (!moreMenuPane.contains(e.target) && e.target !== btnMoreMenu) {
        moreMenuPane.classList.remove('open');
        btnMoreMenu.setAttribute('aria-expanded', 'false');
      }
    });
  }

  // Weights & Decider Drawer Toggle (single unified handler + outside-click close)
  if (el.weightsToggleBtn && el.weightsDrawer) {
    el.weightsToggleBtn.addEventListener('click', e => {
      e.stopPropagation();
      const isOpen = el.weightsDrawer.classList.toggle('open');
      el.weightsToggleBtn.classList.toggle('active', isOpen);
      el.weightsToggleBtn.setAttribute('aria-expanded', String(isOpen));
    });
    document.addEventListener('click', e => {
      if (
        el.weightsDrawer.classList.contains('open') &&
        !el.weightsDrawer.contains(e.target) &&
        !el.weightsToggleBtn.contains(e.target)
      ) {
        el.weightsDrawer.classList.remove('open');
        el.weightsToggleBtn.classList.remove('active');
        el.weightsToggleBtn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  // Cluster Legend Panel Collapse Toggle
  const btnToggleLegend = document.getElementById('btn-toggle-legend');
  const legendPanel = document.getElementById('cluster-legend-panel');
  if (btnToggleLegend && legendPanel) {
    btnToggleLegend.addEventListener('click', () => {
      legendPanel.classList.toggle('collapsed');
    });
  }

  // Probe Image Trigger
  const btnProbeTrigger = document.getElementById('btn-probe-trigger');
  if (btnProbeTrigger) {
    btnProbeTrigger.addEventListener('click', () => {
      const probeInput = document.getElementById('probe-file-input');
      if (probeInput) probeInput.click();
    });
  }

  loadInitialData();
});
