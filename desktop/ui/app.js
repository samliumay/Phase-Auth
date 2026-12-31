// Phase-Auth Desktop workbench controller.
// Communicates solely via Tauri 2 IPC (`window.__TAURI_INTERNALS__.invoke`) for the
// six explicit commands declared in `capabilities/main.json`.
{
  'use strict';

  const tauri = window.__TAURI_INTERNALS__;
  const $ = (id) => document.getElementById(id);
  const MAX_WAV_BYTES = 16 * 1024 * 1024; // 16 MiB cap matching Rust verifier

  const state = {
    defaults: null,
    lastResult: null,
    lastFilter: null,
    activeSignalTab: 'phase',
    selectedWav: null, // { name, base64 }
    timelineMeta: null,
    detectorMode: 'analytic',
    modelStatus: { trained: false, summary: null },
    training: false,
  };

  // ---------- Theme management ----------
  const THEME_MODES = ['system', 'light', 'dark'];
  const applyTheme = (mode) => {
    if (mode === 'light' || mode === 'dark') {
      document.documentElement.dataset.theme = mode;
    } else {
      delete document.documentElement.dataset.theme;
    }
    $('themeBtn').textContent = `Theme: ${mode}`;
    try {
      localStorage.setItem('phase_auth_theme', mode);
    } catch (_) {
      /* ignore storage errors */
    }
    if (state.lastResult) {
      drawTimeline(state.lastResult);
      drawSignalChart();
    } else if (state.lastFilter) {
      drawSignalChart();
    }
  };

  const initTheme = () => {
    let saved = 'system';
    try {
      const v = localStorage.getItem('phase_auth_theme');
      if (THEME_MODES.includes(v)) saved = v;
    } catch (_) {
      /* ignore */
    }
    applyTheme(saved);
    $('themeBtn').addEventListener('click', () => {
      const cur = document.documentElement.dataset.theme || 'system';
      const next = THEME_MODES[(THEME_MODES.indexOf(cur) + 1) % THEME_MODES.length];
      applyTheme(next);
    });
  };

  // ---------- IPC wrapper ----------
  const invoke = async (cmd, payload) => {
    if (!tauri || typeof tauri.invoke !== 'function') {
      throw new Error('Tauri IPC bridge not available. Launch via `phase-auth-desktop` or `npm run dev`.');
    }
    return tauri.invoke(cmd, payload);
  };

  const showError = (msg) => {
    const el = $('errorBanner');
    if (!msg) {
      el.hidden = true;
      el.textContent = '';
    } else {
      el.hidden = false;
      el.textContent = msg;
    }
  };

  const setBusy = (busy, label) => {
    $('runBtn').disabled = busy;
    $('wavBtn').disabled = busy || !state.selectedWav;
    const badge = $('runBadge');
    badge.className = busy ? 'badge run' : 'badge ok';
    badge.textContent = label || (busy ? 'Running DSP…' : 'Ready');
  };

  // ---------- Dual-GMM Trainer state & rendering ----------
  const applyRuleInputs = (theta, m, n) => {
    $('threshold').value = Number(theta).toFixed(4);
    $('quorumM').value = String(m);
    $('quorumN').value = String(n);
  };

  const setDetectorMode = (mode) => {
    if (mode === 'gmm' && !state.modelStatus.trained) return;
    state.detectorMode = mode === 'gmm' ? 'gmm' : 'analytic';
    $('modeAnalytic').setAttribute('aria-selected', String(state.detectorMode === 'analytic'));
    $('modeGmm').setAttribute('aria-selected', String(state.detectorMode === 'gmm'));

    if (state.detectorMode === 'gmm' && state.modelStatus.summary) {
      const s = state.modelStatus.summary;
      applyRuleInputs(s.calibrated_theta, s.calibrated_m, s.calibrated_n);
    } else if (state.detectorMode === 'analytic' && state.defaults) {
      applyRuleInputs(state.defaults.threshold, state.defaults.quorum_m, state.defaults.quorum_n);
    }
  };

  const makeStatTile = (label, value, wide = false) => {
    const tile = document.createElement('div');
    tile.className = wide ? 'gmm-stat wide' : 'gmm-stat';
    const k = document.createElement('span');
    k.textContent = label;
    const v = document.createElement('strong');
    v.textContent = value;
    tile.append(k, v);
    return tile;
  };

  const renderModelStatus = (status) => {
    state.modelStatus = status || { trained: false, summary: null };
    const badge = $('gmmStatusBadge');
    const gmmTab = $('modeGmm');
    const metrics = $('gmmMetrics');

    if (state.modelStatus.trained && state.modelStatus.summary) {
      const s = state.modelStatus.summary;
      badge.className = 'badge ok';
      badge.textContent = `Trained (K=${s.k_components})`;
      gmmTab.disabled = false;
      gmmTab.title = `Dual-GMM (K=${s.k_components}, calibrated ${s.calibrated_m}/${s.calibrated_n} @ θ=${s.calibrated_theta.toFixed(4)})`;
      $('trainGmmBtn').textContent = 'Retrain Dual-GMM';

      metrics.textContent = '';
      metrics.append(
        makeStatTile('Elapsed', `${s.elapsed_ms} ms`),
        makeStatTile('Dev AUC', s.dev_auc.toFixed(4)),
        makeStatTile('Dev EER', `${(s.dev_eer * 100).toFixed(2)}%`),
        makeStatTile('Call FAR / FRR', `${(s.call_far * 100).toFixed(2)}% / ${(s.call_frr * 100).toFixed(2)}%`),
        makeStatTile('Calibrated M/N & θ', `${s.calibrated_m}/${s.calibrated_n} @ θ = ${s.calibrated_theta.toFixed(4)}`, true),
        makeStatTile('EM Iters (P / A)', `${s.present_iters} / ${s.absent_iters} · ${s.train_pos_windows}+${s.train_neg_windows}w`, true)
      );
      metrics.hidden = false;
    } else {
      badge.className = 'badge';
      badge.textContent = 'Untrained';
      gmmTab.disabled = true;
      gmmTab.title = 'Train & calibrate Dual-GMM first';
      $('trainGmmBtn').textContent = 'Train & Calibrate Dual-GMM';
      metrics.textContent = '';
      metrics.hidden = true;
      if (state.detectorMode === 'gmm') {
        setDetectorMode('analytic');
      }
    }
  };

  // ---------- Read form values ----------
  const readParams = () => ({
    session_key: $('sessionKey').value.trim() || 'phase-auth-shared-secret-2026',
    scenario: $('scenario').value,
    channel: $('channel').value,
    threshold: Number.parseFloat($('threshold').value),
    quorum_m: Number.parseInt($('quorumM').value, 10),
    quorum_n: Number.parseInt($('quorumN').value, 10),
    duration_s: Number.parseInt($('durationS').value, 10),
    strength: Number.parseFloat($('strength').value),
    n_x: Number.parseInt($('counterNx').value, 10) || 0,
    n_y: Number.parseInt($('counterNy').value, 10) || 0,
    detector_mode: state.detectorMode,
  });

  // ---------- Render helpers ----------
  const formatStatusLabel = (code) => {
    const map = {
      WARMING_UP: 'Warming up',
      VERIFIED: 'Verified',
      REJECTED: 'Rejected',
      UNVERIFIED: 'Unverified',
      DOUBLE_APPROVED: 'Double Approved',
      A_REJECTED: 'A Rejected',
      B_REJECTED: 'B Rejected',
      BOTH_FAILED: 'Both Rejected',
    };
    return map[code] || code;
  };

  const badgeTone = (code) => {
    if (code === 'VERIFIED' || code === 'DOUBLE_APPROVED') return 'ok';
    if (code === 'WARMING_UP') return 'warn';
    return 'bad';
  };

  const renderFilterInfo = (flt) => {
    state.lastFilter = flt;
    $('keyFp').textContent = `${flt.key_fingerprint}…`;
    const list = $('poleList');
    list.textContent = '';
    flt.poles.forEach((p, idx) => {
      const row = document.createElement('div');
      row.className = 'pole-item';
      const left = document.createElement('strong');
      left.textContent = `Pole ${idx + 1} · ${p.freq_hz.toFixed(1)} Hz`;
      const right = document.createElement('span');
      right.className = 'mono meta';
      right.textContent = `r=${p.radius.toFixed(4)} · τ=${p.peak_gd_ms.toFixed(2)} ms`;
      row.append(left, right);
      list.appendChild(row);
    });
    $('magCheck').textContent = `Unit-magnitude check: max ||H(e^jω)| − 1| = ${flt.max_mag_error.toExponential(2)}`;
    if (state.activeSignalTab === 'phase') drawSignalChart();
  };

  const renderResult = (res) => {
    state.lastResult = res;

    // Verdict hero
    const hero = $('verdictHero');
    hero.dataset.state = res.verified ? 'verified' : 'rejected';
    $('verdictBadge').textContent = `${res.scenario_label} · ${res.channel_label} · ${res.detector_label}`;
    $('verdictHeadline').textContent = res.headline;
    $('verdictSub').textContent = res.subtitle;
    $('verdictStamp').textContent = res.verdict;

    $('kpiBChecksA').textContent = `${res.b_verifies_a_pct.toFixed(1)}%`;
    $('kpiAChecksB').textContent = `${res.a_verifies_b_pct.toFixed(1)}%`;
    $('kpiPesq').textContent = res.quality.pesq_wb.toFixed(3);
    $('kpiStoi').textContent = res.quality.stoi.toFixed(4);
    $('kpiSnr').textContent = `${res.quality.channel_snr_db.toFixed(1)} dB`;

    $('sourceTag').textContent = res.source_label;
    $('timelineMeta').textContent =
      `${res.detector_label} (D = 8 decoys, w ± 1 tolerance) · θ = ${res.rule.threshold.toFixed(4)}, quorum ${res.rule.m}/${res.rule.n}`;

    renderFilterInfo(res.filter_window0);
    renderAuditTable(res);
    drawTimeline(res);
    drawSignalChart();
  };

  const renderAuditTable = (res) => {
    const tbody = $('auditBody');
    tbody.textContent = '';
    for (const w of res.windows) {
      const tr = document.createElement('tr');

      const tdWin = document.createElement('td');
      tdWin.className = 'mono';
      tdWin.textContent = `${w.second}–${w.second + 1}s`;

      const tdVad = document.createElement('td');
      tdVad.textContent = `${w.a_voiced ? 'Yes' : 'No'} / ${w.b_voiced ? 'Yes' : 'No'}`;

      const tdScAb = document.createElement('td');
      tdScAb.className = 'num';
      tdScAb.textContent = w.score_b_checks_a == null ? '—' : w.score_b_checks_a.toFixed(3);

      const tdScBa = document.createElement('td');
      tdScBa.className = 'num';
      tdScBa.textContent = w.score_a_checks_b == null ? '—' : w.score_a_checks_b.toFixed(3);

      const tdStAb = document.createElement('td');
      tdStAb.textContent = `${formatStatusLabel(w.status_b_checks_a)} (${w.count_b_checks_a}/${w.seen_b_checks_a})`;

      const tdStBa = document.createElement('td');
      tdStBa.textContent = `${formatStatusLabel(w.status_a_checks_b)} (${w.count_a_checks_b}/${w.seen_a_checks_b})`;

      const tdMut = document.createElement('td');
      const b = document.createElement('span');
      b.className = `badge ${badgeTone(w.mutual_status)}`;
      b.textContent = formatStatusLabel(w.mutual_status);
      tdMut.appendChild(b);

      tr.append(tdWin, tdVad, tdScAb, tdScBa, tdStAb, tdStBa, tdMut);
      tbody.appendChild(tr);
    }
  };

  // ---------- HiDPI Canvas utilities ----------
  const setupCanvas = (canvas, cssHeight) => {
    const dpr = Math.max(window.devicePixelRatio || 1, 1);
    const width = Math.max(canvas.parentElement.clientWidth, 320);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.height = `${cssHeight}px`;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, cssHeight);
    return { ctx, width, height: cssHeight };
  };

  // ---------- Chart 1: Window-by-Window Auth Score Timeline ----------
  const drawTimeline = (res, hoverIdx = -1) => {
    const canvas = $('timelineCanvas');
    const { ctx, width, height } = setupCanvas(canvas, 250);
    const wins = res.windows;
    if (!wins.length) return;

    const pad = { l: 46, r: 16, t: 22, b: 30 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;

    const scores = [res.rule.threshold];
    for (const w of wins) {
      if (w.score_b_checks_a != null) scores.push(w.score_b_checks_a);
      if (w.score_a_checks_b != null) scores.push(w.score_a_checks_b);
    }
    const yMin = Math.min(-2.5, Math.floor(Math.min(...scores) - 0.8));
    const yMax = Math.max(3.0, Math.ceil(Math.max(...scores) + 0.8));

    const xFor = (i) => pad.l + (wins.length === 1 ? plotW * 0.5 : (i / (wins.length - 1)) * plotW);
    const yFor = (v) => pad.t + plotH * (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6));

    const isDark =
      document.documentElement.dataset.theme === 'dark' ||
      (!document.documentElement.dataset.theme && window.matchMedia('(prefers-color-scheme: dark)').matches);

    const gridColor = isDark ? 'rgba(235,238,245,0.09)' : 'rgba(22,25,32,0.09)';
    const textMuted = isDark ? '#8b909c' : '#646a76';
    const colA = '#3b63f6';
    const colB = '#dc3545';
    const colOk = isDark ? '#74d3a1' : '#17724a';

    // Per-window background state tints
    const colW = wins.length > 1 ? plotW / (wins.length - 1) : plotW;
    wins.forEach((w, i) => {
      const x0 = Math.max(pad.l, xFor(i) - colW * 0.5);
      const x1 = Math.min(pad.l + plotW, xFor(i) + colW * 0.5);
      if (w.mutual_status === 'DOUBLE_APPROVED') {
        ctx.fillStyle = isDark ? 'rgba(116,211,161,0.08)' : 'rgba(23,114,74,0.07)';
      } else if (w.mutual_status === 'WARMING_UP') {
        ctx.fillStyle = isDark ? 'rgba(235,238,245,0.04)' : 'rgba(22,25,32,0.04)';
      } else {
        ctx.fillStyle = isDark ? 'rgba(255,143,152,0.09)' : 'rgba(176,38,52,0.07)';
      }
      ctx.fillRect(x0, pad.t, x1 - x0, plotH);
    });

    // Horizontal gridlines & Y-axis labels
    const ticks = 5;
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let t = 0; t <= ticks; t++) {
      const val = yMin + ((yMax - yMin) * t) / ticks;
      const y = yFor(val);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = textMuted;
      ctx.fillText(val.toFixed(1), pad.l - 6, y);
    }

    // Threshold dashed line
    const yTh = yFor(res.rule.threshold);
    ctx.save();
    ctx.strokeStyle = isDark ? '#f1c26e' : '#8a5300';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yTh);
    ctx.lineTo(pad.l + plotW, yTh);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = isDark ? '#f1c26e' : '#8a5300';
    ctx.textAlign = 'left';
    ctx.fillText(`θ = ${res.rule.threshold.toFixed(4)}`, pad.l + 6, yTh - 8);

    // Hijack marker if active
    if (res.hijack_second != null && res.hijack_second < wins.length) {
      const xh = xFor(res.hijack_second) - colW * 0.5;
      ctx.save();
      ctx.strokeStyle = colB;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(xh, pad.t);
      ctx.lineTo(xh, pad.t + plotH);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = colB;
      ctx.textAlign = 'left';
      ctx.fillText(`Hijack @ ${res.hijack_second}s`, xh + 4, pad.t + 12);
    }

    // M-of-N pass markers along top edge
    wins.forEach((w, i) => {
      const x = xFor(i);
      const passed = w.mutual_status === 'DOUBLE_APPROVED';
      ctx.fillStyle = passed ? colOk : w.mutual_status === 'WARMING_UP' ? textMuted : colB;
      ctx.fillRect(x - 4, 6, 8, 6);
    });

    // Draw series lines
    const drawSeries = (getter, color, square) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      let started = false;
      wins.forEach((w, i) => {
        const val = getter(w);
        if (val == null) {
          started = false;
          return;
        }
        const x = xFor(i);
        const y = yFor(val);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();

      wins.forEach((w, i) => {
        const val = getter(w);
        if (val == null) return;
        const x = xFor(i);
        const y = yFor(val);
        ctx.fillStyle = color;
        if (square) {
          ctx.fillRect(x - 3.5, y - 3.5, 7, 7);
        } else {
          ctx.beginPath();
          ctx.arc(x, y, 4, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    };

    drawSeries((w) => w.score_b_checks_a, colA, false);
    drawSeries((w) => w.score_a_checks_b, colB, true);

    // Hover highlight vertical line
    if (hoverIdx >= 0 && hoverIdx < wins.length) {
      const hx = xFor(hoverIdx);
      ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.28)' : 'rgba(22,25,32,0.25)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + plotH);
      ctx.stroke();
    }

    // X-axis second ticks
    ctx.fillStyle = textMuted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const step = wins.length <= 16 ? 1 : 2;
    for (let i = 0; i < wins.length; i += step) {
      ctx.fillText(`${i}s`, xFor(i), pad.t + plotH + 8);
    }

    state.timelineMeta = { pad, plotW, count: wins.length, width };
  };

  // ---------- Chart 2: All-Pass Phase/GD or Waveform Comparison ----------
  const drawSignalChart = () => {
    const canvas = $('signalCanvas');
    const { ctx, width, height } = setupCanvas(canvas, 220);
    const isDark =
      document.documentElement.dataset.theme === 'dark' ||
      (!document.documentElement.dataset.theme && window.matchMedia('(prefers-color-scheme: dark)').matches);
    const gridColor = isDark ? 'rgba(235,238,245,0.09)' : 'rgba(22,25,32,0.09)';
    const textMuted = isDark ? '#8b909c' : '#646a76';

    if (state.activeSignalTab === 'phase') {
      const flt = state.lastFilter;
      if (!flt || !flt.curve.length) return;
      $('signalChartTitle').textContent = `All-Pass Group Delay & Phase Response (${flt.direction}, w=${flt.window_index})`;
      $('signalChartSub').textContent =
        `Unit magnitude |H(e^jω)| = 1.0 (max err ${flt.max_mag_error.toExponential(1)}) · Solid blue = Group Delay (ms) · Dashed amber = Blauert-Laws cap · Faint gray = Phase (rad)`;

      const pad = { l: 46, r: 44, t: 16, b: 28 };
      const plotW = width - pad.l - pad.r;
      const plotH = height - pad.t - pad.b;

      const fMin = flt.curve[0].freq_hz;
      const fMax = flt.curve[flt.curve.length - 1].freq_hz;
      const gdMax = Math.max(
        4.0,
        ...flt.curve.map((p) => Math.max(p.group_delay_ms, p.blauert_limit_ms))
      ) * 1.12;

      const xFor = (f) => pad.l + ((f - fMin) / (fMax - fMin)) * plotW;
      const yGd = (g) => pad.t + plotH * (1 - g / gdMax);
      const yPh = (ph) => pad.t + plotH * (1 - (ph + Math.PI) / (2 * Math.PI));

      // Grid
      ctx.font = '11px ui-monospace, monospace';
      for (let t = 0; t <= 4; t++) {
        const val = (gdMax * t) / 4;
        const y = yGd(val);
        ctx.strokeStyle = gridColor;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + plotW, y);
        ctx.stroke();
        ctx.fillStyle = textMuted;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${val.toFixed(1)}`, pad.l - 6, y);
      }

      // Phase trace (secondary right axis -pi..+pi)
      ctx.strokeStyle = isDark ? 'rgba(233,234,238,0.28)' : 'rgba(22,25,32,0.22)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      flt.curve.forEach((p, idx) => {
        const x = xFor(p.freq_hz);
        const y = yPh(p.phase_rad);
        if (idx === 0 || Math.abs(p.phase_rad - flt.curve[idx - 1].phase_rad) > Math.PI) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();

      // Blauert-Laws threshold curve
      ctx.save();
      ctx.strokeStyle = isDark ? '#f1c26e' : '#8a5300';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      flt.curve.forEach((p, idx) => {
        const x = xFor(p.freq_hz);
        const y = yGd(p.blauert_limit_ms);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();

      // Group delay curve
      ctx.strokeStyle = '#3b63f6';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      flt.curve.forEach((p, idx) => {
        const x = xFor(p.freq_hz);
        const y = yGd(p.group_delay_ms);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Pole markers
      for (const pole of flt.poles) {
        const xp = xFor(pole.freq_hz);
        const yp = yGd(pole.peak_gd_ms);
        ctx.fillStyle = '#3b63f6';
        ctx.beginPath();
        ctx.arc(xp, yp, 4, 0, Math.PI * 2);
        ctx.fill();
      }

      // X-axis frequency ticks
      ctx.fillStyle = textMuted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (const f of [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]) {
        ctx.fillText(`${f} Hz`, xFor(f), pad.t + plotH + 8);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('+π', pad.l + plotW + 6, yPh(Math.PI));
      ctx.fillText('0', pad.l + plotW + 6, yPh(0));
      ctx.fillText('−π', pad.l + plotW + 6, yPh(-Math.PI));
    } else {
      const wf = state.lastResult && state.lastResult.waveform;
      if (!wf || !wf.original.length) return;
      $('signalChartTitle').textContent = `Waveform Comparison (${wf.duration_ms.toFixed(0)} ms Voiced Slice)`;
      $('signalChartSub').textContent =
        'Gray = Original speech · Blue = Phase-keyed speech (identical spectral magnitude, sub-threshold phase dispersion).';

      const pad = { l: 46, r: 16, t: 16, b: 28 };
      const plotW = width - pad.l - pad.r;
      const plotH = height - pad.t - pad.b;

      const peak = Math.max(
        0.2,
        ...wf.original.map(Math.abs),
        ...wf.marked.map(Math.abs)
      ) * 1.1;

      const xFor = (i) => pad.l + (i / (wf.original.length - 1)) * plotW;
      const yFor = (v) => pad.t + plotH * (0.5 - v / (2 * peak));

      // Zero axis
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(pad.l, yFor(0));
      ctx.lineTo(pad.l + plotW, yFor(0));
      ctx.stroke();

      const drawWave = (arr, color, lw) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.beginPath();
        arr.forEach((v, i) => {
          const x = xFor(i);
          const y = yFor(v);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      };

      drawWave(wf.original, isDark ? 'rgba(233,234,238,0.42)' : 'rgba(22,25,32,0.35)', 1.5);
      drawWave(wf.marked, '#3b63f6', 1.6);

      ctx.font = '11px ui-monospace, monospace';
      ctx.fillStyle = textMuted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`+${peak.toFixed(2)}`, pad.l - 6, pad.t + 6);
      ctx.fillText('0.00', pad.l - 6, yFor(0));
      ctx.fillText(`−${peak.toFixed(2)}`, pad.l - 6, pad.t + plotH - 6);

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let t = 0; t <= 4; t++) {
        const ms = wf.start_ms + (wf.duration_ms * t) / 4;
        ctx.fillText(`${ms.toFixed(0)} ms`, pad.l + (plotW * t) / 4, pad.t + plotH + 8);
      }
    }
  };

  // ---------- Actions ----------
  const runSimulation = async () => {
    showError(null);
    setBusy(true, 'Running DSP…');
    try {
      const result = await invoke('run_call_simulation', { request: readParams() });
      renderResult(result);
      setBusy(false, result.verified ? 'Verified' : 'Rejected');
      $('runBadge').className = result.verified ? 'badge ok' : 'badge bad';
    } catch (e) {
      showError(String(e));
      setBusy(false, 'Error');
      $('runBadge').className = 'badge bad';
    }
  };

  const trainDualGmm = async () => {
    if (state.training) return;
    showError(null);
    state.training = true;
    const btn = $('trainGmmBtn');
    const badge = $('gmmStatusBadge');
    btn.disabled = true;
    btn.textContent = 'Training Dual-GMM…';
    badge.className = 'badge run';
    badge.textContent = 'Training…';

    const train_speakers = Number.parseInt($('trainSpeakers').value, 10);
    const dev_speakers = Number.parseInt($('devSpeakers').value, 10);
    const k_components = Number.parseInt($('gmmComponents').value, 10);

    try {
      const summary = await invoke('train_dual_gmm', {
        train_speakers,
        dev_speakers,
        k_components,
      });
      renderModelStatus({ trained: true, summary });
      setDetectorMode('gmm');
      await runSimulation();
    } catch (e) {
      showError(String(e));
      renderModelStatus(state.modelStatus);
    } finally {
      state.training = false;
      btn.disabled = false;
    }
  };

  const inspectFilter = async () => {
    const p = readParams();
    const baseWin = state.defaults ? state.defaults.start_window : 1500000;
    const offset = Number.parseInt($('inspectWin').value, 10) || 0;
    try {
      const flt = await invoke('inspect_filter_response', {
        request: {
          session_key: p.session_key,
          direction: $('inspectDir').value,
          n_x: p.n_x,
          n_y: p.n_y,
          window_index: baseWin + offset,
          strength: p.strength,
        },
      });
      renderFilterInfo(flt);
    } catch (e) {
      showError(String(e));
    }
  };

  const runWavVerification = async () => {
    if (!state.selectedWav) return;
    showError(null);
    setBusy(true, 'Verifying WAV…');
    const p = readParams();
    try {
      const result = await invoke('verify_wav_file', {
        request: {
          wav_base64: state.selectedWav.base64,
          file_name: state.selectedWav.name,
          session_key: p.session_key,
          scenario: p.scenario,
          channel: p.channel,
          threshold: p.threshold,
          quorum_m: p.quorum_m,
          quorum_n: p.quorum_n,
          strength: p.strength,
          n_x: p.n_x,
          n_y: p.n_y,
          detector_mode: p.detector_mode,
        },
      });
      renderResult(result);
      setBusy(false, result.verified ? 'Verified' : 'Rejected');
      $('runBadge').className = result.verified ? 'badge ok' : 'badge bad';
    } catch (e) {
      showError(String(e));
      setBusy(false, 'Error');
      $('runBadge').className = 'badge bad';
    }
  };

  // ---------- Event wiring ----------
  const wireEvents = () => {
    $('simForm').addEventListener('submit', (e) => {
      e.preventDefault();
      runSimulation();
    });

    $('trainGmmBtn').addEventListener('click', trainDualGmm);

    $('modeAnalytic').addEventListener('click', () => {
      setDetectorMode('analytic');
      if (state.lastResult) runSimulation();
    });
    $('modeGmm').addEventListener('click', () => {
      if (!state.modelStatus.trained) return;
      setDetectorMode('gmm');
      if (state.lastResult) runSimulation();
    });

    $('randKeyBtn').addEventListener('click', () => {
      const bytes = new Uint8Array(6);
      crypto.getRandomValues(bytes);
      const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
      $('sessionKey').value = `phase-auth-${hex}`;
      inspectFilter();
    });

    $('inspectDir').addEventListener('change', inspectFilter);
    $('inspectWin').addEventListener('change', inspectFilter);

    $('wavInput').addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) {
        state.selectedWav = null;
        $('wavBtn').disabled = true;
        return;
      }
      if (file.size > MAX_WAV_BYTES) {
        state.selectedWav = null;
        $('wavBtn').disabled = true;
        $('wavInput').value = '';
        showError('Selected WAV file exceeds the 16 MiB upload limit.');
        return;
      }
      showError(null);
      const reader = new FileReader();
      reader.onload = () => {
        const buf = new Uint8Array(reader.result);
        let bin = '';
        for (let i = 0; i < buf.length; i += 0x8000) {
          bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
        }
        state.selectedWav = { name: file.name, base64: btoa(bin) };
        $('wavBtn').disabled = false;
      };
      reader.readAsArrayBuffer(file);
    });

    $('wavBtn').addEventListener('click', runWavVerification);

    for (const btn of document.querySelectorAll('.seg-tabs[role="tablist"] button[data-tab]')) {
      btn.addEventListener('click', () => {
        state.activeSignalTab = btn.dataset.tab;
        for (const other of document.querySelectorAll('.seg-tabs[role="tablist"] button[data-tab]')) {
          other.setAttribute('aria-selected', String(other === btn));
        }
        drawSignalChart();
      });
    }

    // Timeline hover tooltip
    const canvas = $('timelineCanvas');
    const tip = $('timelineTip');
    canvas.addEventListener('mousemove', (ev) => {
      const res = state.lastResult;
      const meta = state.timelineMeta;
      if (!res || !meta || meta.count === 0) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const frac = (x - meta.pad.l) / Math.max(meta.plotW, 1);
      const idx = Math.round(frac * (meta.count - 1));
      if (idx < 0 || idx >= meta.count) {
        tip.hidden = true;
        drawTimeline(res, -1);
        return;
      }
      const w = res.windows[idx];
      drawTimeline(res, idx);
      tip.textContent =
        `Sec ${w.second}–${w.second + 1}s | B←A: ${w.score_b_checks_a ?? '—'} (${w.count_b_checks_a}/${w.seen_b_checks_a}) | A←B: ${w.score_a_checks_b ?? '—'} (${w.count_a_checks_b}/${w.seen_a_checks_b}) | ${formatStatusLabel(w.mutual_status)}`;
      tip.hidden = false;
      const tipX = Math.min(Math.max(x + 12, 8), rect.width - tip.offsetWidth - 8);
      tip.style.left = `${tipX}px`;
      tip.style.top = '10px';
    });
    canvas.addEventListener('mouseleave', () => {
      tip.hidden = true;
      if (state.lastResult) drawTimeline(state.lastResult, -1);
    });

    window.addEventListener('resize', () => {
      if (state.lastResult) drawTimeline(state.lastResult);
      drawSignalChart();
    });
  };

  // ---------- Bootstrap ----------
  const boot = async () => {
    initTheme();
    wireEvents();
    try {
      const [defs, modelStatus] = await Promise.all([
        invoke('get_defaults'),
        invoke('get_model_status'),
      ]);
      state.defaults = defs;
      $('sessionKey').value = defs.session_key;
      $('counterNx').value = String(defs.n_x);
      $('counterNy').value = String(defs.n_y);
      $('threshold').value = String(defs.threshold);
      $('quorumM').value = String(defs.quorum_m);
      $('quorumN').value = String(defs.quorum_n);
      $('durationS').value = String(defs.duration_s);
      $('strength').value = String(defs.strength);

      const populate = (el, items) => {
        el.textContent = '';
        for (const item of items) {
          const opt = document.createElement('option');
          opt.value = item.id;
          opt.textContent = item.label;
          el.appendChild(opt);
        }
      };
      populate($('scenario'), defs.scenarios);
      populate($('channel'), defs.channels);
      renderModelStatus(modelStatus);
      await runSimulation();
    } catch (e) {
      showError(String(e));
      setBusy(false, 'Offline');
    }
  };

  boot();
}
