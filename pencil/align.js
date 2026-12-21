"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const palette = ["#13766f", "#bf563c", "#386c9b", "#a16a16", "#775b91", "#3d8060", "#9b4661", "#576879"];
  let rows = [], current = null, entries = [], cursorMap = new Map(), boundaries = [];
  let suggestions = { automatic: null, automatic_note: null };
  let selected = 0, cursor = 1, zoom = 1, loadedFromServer = false;

  function message(text, issue = false) {
    $("status").textContent = text;
    $("status").classList.toggle("issue", issue);
  }

  function indexEntries() {
    entries = [];
    cursorMap = new Map();
    current.strokes.forEach((stroke, strokeIndex) => {
      const strokeEntries = [];
      stroke.points.forEach((point, displayIndex) => {
        const pointIndex = point.point_index ?? displayIndex;
        const entry = { strokeIndex, pointIndex, point, ordinal: entries.length };
        entries.push(entry);
        strokeEntries.push(entry);
        cursorMap.set(`${strokeIndex}:${pointIndex}`, entry.ordinal);
      });
      strokeEntries.forEach((entry, index) => {
        entry.before = strokeEntries[Math.max(0, index - 1)];
        entry.after = strokeEntries[Math.min(strokeEntries.length - 1, index + 1)];
      });
    });
  }

  function position(boundary) {
    if (!boundary) return null;
    return cursorMap.get(`${boundary.stroke_index}:${boundary.point_index}`) ?? null;
  }

  function validAnchor(ordinal) {
    if (!Number.isInteger(ordinal) || ordinal <= 0) return false;
    const phase = entries[ordinal]?.point.phase;
    return phase === "down" || phase === "move";
  }

  function anchorWarning(index, ordinal) {
    const pair = [...current.text].slice(index, index + 2).join("→");
    const reason = entries[ordinal]?.point.phase === "up" ? "抬笔点不能作为下一字的起点" : "所选采样点无效";
    return `「${pair}」${reason}。换笔请选择下一笔的落笔点，连笔请选择笔内移动点。`;
  }

  function invalidBoundary() {
    return boundaries.findIndex(b => b && !validAnchor(position(b)));
  }

  function transitionLabel(ordinal) {
    if (!Number.isInteger(ordinal) || !entries[ordinal - 1] || !entries[ordinal]) return "";
    if (!validAnchor(ordinal)) return "无效字界，请重选";
    return entries[ordinal - 1].strokeIndex === entries[ordinal].strokeIndex ? "同笔" : "抬笔";
  }

  function drawSuggestion(boundary) {
    const ordinal = position(boundary);
    const entry = ordinal == null ? null : entries[ordinal];
    if (!entry) return;
    const ctx = $("ink").getContext("2d");
    const scale = fitScale();
    const color = "#386c9b";
    ctx.save();
    ctx.translate(entry.point.x, entry.point.y);
    ctx.lineWidth = 2.2 / scale;
    ctx.strokeStyle = color;
    ctx.fillStyle = "#fff";
    const radius = 6.2 / scale;
    ctx.beginPath();
    ctx.moveTo(0, -radius);
    ctx.lineTo(radius, 0);
    ctx.lineTo(0, radius);
    ctx.lineTo(-radius, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function boundaryPositions() {
    return boundaries.map(position);
  }

  function selectedForCurrent() {
    const positions = boundaryPositions();
    const before = selected === 0 ? 0 : positions[selected - 1];
    const after = positions[selected + 1];
    let min = before == null ? 1 : before + 1;
    let max = after == null ? entries.length - 1 : after - 1;
    min = Math.max(1, min);
    max = Math.min(entries.length - 1, max);
    return { min, max };
  }

  function fitScale() {
    const usable = Math.max(280, $("stage").clientWidth - 40);
    const natural = current.canvas.width || 1000;
    return Math.min(1.4, usable / natural) * zoom;
  }

  function render() {
    if (!current) return;
    updateCursorControls();
    const canvas = $("ink"), scale = fitScale(), dpr = window.devicePixelRatio || 1;
    const cssWidth = Math.round(current.canvas.width * scale);
    const cssHeight = Math.round(current.canvas.height * scale);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
    canvas.width = Math.max(1, Math.round(cssWidth * dpr));
    canvas.height = Math.max(1, Math.round(cssHeight * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, current.canvas.width, current.canvas.height);
    const positions = boundaryPositions();
    const complete = positions.every(Number.isInteger);
    for (const [strokeIndex, stroke] of current.strokes.entries()) {
      const pts = stroke.points;
      for (let i = 1; i < pts.length; i++) {
        const ordinal = cursorMap.get(`${strokeIndex}:${pts[i].point_index ?? i}`);
        const charIndex = ordinal == null ? 0 : positions.filter(p => p != null && p <= ordinal).length;
        ctx.beginPath();
        ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
        ctx.lineTo(pts[i].x, pts[i].y);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.strokeStyle = complete ? palette[charIndex % palette.length] : "#34464c";
        ctx.lineWidth = Math.max(1.2 / scale, Math.min(3.8 / scale, (pts[i].width || 2) * .8));
        ctx.stroke();
      }
    }
    drawSuggestion(suggestions.automatic?.[selected]);
    positions.forEach((p, i) => {
      if (p == null) return;
      const e = entries[p];
      const selectedMarker = i === selected;
      ctx.beginPath();
      ctx.arc(e.point.x, e.point.y, selectedMarker ? 7 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = selectedMarker ? "#e87824" : "#fff";
      ctx.fill();
      ctx.lineWidth = selectedMarker ? 2.2 : 1.7;
      ctx.strokeStyle = selectedMarker ? "#7d301a" : "#182b30";
      ctx.stroke();
    });
    if (Number.isInteger(cursor) && entries[cursor]) {
      const p = entries[cursor].point;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
      ctx.strokeStyle = "#d89126";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  function renderGlyphs() {
    const root = $("glyphs");
    root.replaceChildren();
    [...current.text].forEach((char, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "glyph";
      button.textContent = char;
      button.title = `选择「${char}」之后的字界`;
      if (i < boundaries.length && boundaries[i]) {
        if (validAnchor(position(boundaries[i]))) button.classList.add("marked");
        else {
          button.classList.add("disagreement");
          button.title = anchorWarning(i, position(boundaries[i]));
        }
      }
      if (i === selected) button.classList.add("selected");
      if (i < boundaries.length) {
        const positions = [
          position(boundaries[i]),
          position(suggestions.automatic?.[i]),
        ].filter(Number.isInteger);
        if (new Set(positions).size > 1) {
          button.classList.add("disagreement");
          button.title += " · 当前草稿与建议位置有差异";
        }
        button.addEventListener("click", () => { selected = i; updateSelected(); });
        root.append(button);
        const sep = document.createElement("span");
        sep.className = "boundary";
        sep.textContent = "|";
        root.append(sep);
      } else {
        button.disabled = true;
        root.append(button);
      }
    });
  }

  function updateSelected() {
    if (!current) return;
    selected = Math.max(0, Math.min(boundaries.length - 1, selected));
    const chars = [...current.text];
    $("activeBoundary").replaceChildren();
    const left = document.createElement("strong"), bar = document.createElement("span"), right = document.createElement("strong");
    left.textContent = chars[selected] || "";
    bar.textContent = "→";
    right.textContent = chars[selected + 1] || "";
    $("activeBoundary").append("字界 ", left, bar, right);
    renderCandidates();
    renderGlyphs();
    render();
    $("prevBoundary").disabled = selected === 0;
    $("nextBoundary").disabled = selected >= boundaries.length - 1;
    $("undoBoundary").disabled = !boundaries[selected];
    const invalid = invalidBoundary();
    $("saveReviewed").disabled = invalid >= 0;
    $("saveReviewed").title = invalid < 0 ? "" : anchorWarning(invalid, position(boundaries[invalid]));
    if (invalid >= 0) message($("saveReviewed").title, true);
  }

  function candidateInfo(boundary) {
    const ordinal = position(boundary);
    if (ordinal == null) return "无位置";
    const entry = entries[ordinal];
    return `点 ${ordinal + 1} · 笔 ${entry.strokeIndex + 1} · 样本 ${entry.pointIndex + 1} · ${transitionLabel(ordinal)}`;
  }

  function renderCandidates() {
    const root = $("boundaryCandidates");
    root.replaceChildren();
    const active = boundaries[selected];
    const activePosition = position(active);
    const options = [
      { key: "draft", label: "当前草稿", value: active },
      { key: "automatic", label: "自动建议", value: suggestions.automatic?.[selected] },
    ];
    for (const option of options) {
      const row = document.createElement("div");
      row.className = `candidate-row candidate-${option.key}`;
      const ordinal = position(option.value);
      const detail = document.createElement("span");
      detail.className = "candidate-detail";
      if (option.key === "automatic" && !suggestions.automatic && suggestions.automatic_note) {
        detail.textContent = suggestions.automatic_note;
      } else {
        detail.textContent = candidateInfo(option.value);
      }
      if (option.key !== "draft" && ordinal != null && activePosition != null && ordinal !== activePosition) {
        row.classList.add("disagreement");
      }
      const name = document.createElement("span");
      name.className = "candidate-name";
      name.textContent = option.label;
      row.append(name, detail);
      if (option.key !== "draft") {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = "设为草稿";
        button.disabled = !validAnchor(ordinal);
        button.title = option.value && button.disabled ? anchorWarning(selected, ordinal)
          : `${option.label}只会填入当前草稿字界`;
        button.addEventListener("click", () => useCandidate(option.key));
        row.append(button);
      }
      root.append(row);
    }
  }

  function useCandidate(kind) {
    const candidate = suggestions[kind]?.[selected];
    if (!candidate) return;
    const ordinal = position(candidate);
    if (!validAnchor(ordinal)) return message(anchorWarning(selected, ordinal), true);
    boundaries[selected] = { ...candidate };
    persistLocal();
    message("自动建议已填入当前草稿，尚未复核");
    updateSelected();
  }

  function updateCursorControls(next = cursor) {
    const { min, max } = selectedForCurrent();
    const slider = $("pointCursor");
    slider.min = String(min);
    slider.max = String(Math.max(min, max));
    const direction = next < cursor ? -1 : 1;
    const requested = Math.max(min, Math.min(max, next ?? min));
    // Cursor movement may skip a release. Never silently move a saved boundary.
    function seek(step) {
      for (let i = requested; i >= min && i <= max; i += step) {
        if (validAnchor(i)) return i;
      }
      return null;
    }
    cursor = seek(direction) ?? seek(-direction);
    slider.disabled = cursor == null;
    slider.value = String(cursor ?? min);
    const entry = entries[cursor];
    $("pointLabel").textContent = entry ? `点 ${cursor + 1} / ${entries.length}` : "无可用字界点";
    $("pointTime").textContent = entry ? `${Math.round(entry.point.t || 0)} ms · 笔 ${entry.strokeIndex + 1} · 样本 ${entry.pointIndex + 1}` : "";
    updateMeasurements(entry);
  }

  function valueText(value, digits = 2) {
    return Number.isFinite(value) ? value.toFixed(digits) : "未记录";
  }

  function localSpeed(entry) {
    if (!entry) return NaN;
    const a = entry.before.point, b = entry.after.point;
    const dt = Number(b.t) - Number(a.t);
    return dt > 0 ? Math.hypot(b.x - a.x, b.y - a.y) * 1000 / dt : NaN;
  }

  function updateMeasurements(entry) {
    const currentPressure = entry?.point.pressure == null ? NaN : Number(entry.point.pressure);
    const currentWidth = entry?.point.width == null ? NaN : Number(entry.point.width);
    const details = entry
      ? `压力 ${valueText(currentPressure)} · 笔宽 ${valueText(currentWidth)} px · 局部速度 ${valueText(localSpeed(entry), 1)} px/s`
      : "";
    const boundaryIndex = position(boundaries[selected]);
    if (boundaryIndex == null || boundaryIndex < 1 || !entries[boundaryIndex]) {
      $("sampleMetrics").textContent = details;
      return;
    }
    const left = entries[boundaryIndex - 1], right = entries[boundaryIndex];
    const a = left.point, b = right.point;
    const elapsed = Number(b.t) - Number(a.t);
    const distance = Math.hypot(b.x - a.x, b.y - a.y);
    const boundary = `${transitionLabel(boundaryIndex)} · 间隔 ${valueText(elapsed, 0)} ms · 位移 ${valueText(distance)} px`;
    $("sampleMetrics").textContent = [details, boundary].filter(Boolean).join("　|　");
  }

  function chooseCursor(next) {
    const { min, max } = selectedForCurrent();
    if (min > max) return message("相邻字界之间没有可用采样点", true);
    updateCursorControls(next);
    if (cursor == null) message("相邻字界之间没有可用的落笔或移动点", true);
    render();
  }

  function chooseBoundary(ordinal) {
    const { min, max } = selectedForCurrent();
    if (!Number.isInteger(ordinal) || ordinal < min || ordinal > max) {
      return message("此点会造成字界倒序或空字，请调整位置", true);
    }
    if (!validAnchor(ordinal)) return message(anchorWarning(selected, ordinal), true);
    const entry = entries[ordinal];
    boundaries[selected] = { stroke_index: entry.strokeIndex, point_index: entry.pointIndex };
    const savedAt = selected;
    const next = boundaries.findIndex((v, i) => i > savedAt && !v);
    if (next >= 0) selected = next;
    else selected = Math.min(boundaries.length - 1, savedAt + 1);
    persistLocal();
    message(`已标记「${[...current.text][savedAt]}」之后的字界`);
    updateSelected();
  }

  function persistLocal() {
    if (!current) return;
    const data = { sha256: current.sha256, boundaries, selected, cursor, at: Date.now() };
    try {
      localStorage.setItem(`paperink-align:${current.path}`, JSON.stringify(data));
    } catch {
      message("本机草稿存储失败", true);
    }
  }

  function restoreLocal() {
    if (!current) return false;
    try {
      const saved = JSON.parse(localStorage.getItem(`paperink-align:${current.path}`) || "null");
      if (!saved || saved.sha256 !== current.sha256 || !Array.isArray(saved.boundaries) || saved.boundaries.length !== boundaries.length) return false;
      boundaries = saved.boundaries;
      selected = Number.isInteger(saved.selected) ? saved.selected : 0;
      cursor = Number.isInteger(saved.cursor) ? saved.cursor : 1;
      return true;
    } catch { return false; }
  }

  async function loadLine(name) {
    message("读取笔迹…");
    $("nextLine").disabled = true;
    $("lineSelect").disabled = true;
    $("saveReviewed").disabled = $("saveDraft").disabled = true;
    try {
      const response = await fetch(`/api/line/${encodeURIComponent(name)}`, { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.status);
      current = data;
      indexEntries();
      suggestions = data.suggestions || { automatic: null, automatic_note: null };
      boundaries = data.alignment?.boundaries?.slice() || Array(Math.max(0, [...data.text].length - 1)).fill(null);
      selected = 0;
      cursor = 1;
      loadedFromServer = !!data.alignment;
      const restoredLocal = restoreLocal();
      const proposed = !loadedFromServer && !restoredLocal && suggestions.automatic;
      if (proposed) boundaries = proposed.slice();
      const invalid = invalidBoundary();
      if (invalid >= 0) {
        selected = invalid;
        cursor = position(boundaries[selected]) ?? 1;
      }
      $("prompt").textContent = `${current.text}　·　${current.path}　·　${current.strokes.length} 笔　·　${entries.length} 点`;
      updateSelected();
      $("lineSelect").value = name;
      $("nextLine").disabled = $("lineSelect").selectedIndex + 1 >= rows.length;
      $("saveDraft").disabled = false;
      $("summary").textContent = `${rows.filter(r => r.status === "reviewed").length} 已复核 · ${rows.filter(r => r.status === "draft").length} 草稿 · ${rows.length} 句`;
      if (invalid < 0) message(proposed ? "已预填自动建议，请逐字核对并修正后再点「复核完成」。" :
        restoredLocal ? "已恢复本机未提交的边界标注" : loadedFromServer ?
        `已读取 ${data.alignment.status === "reviewed" ? "已复核" : "草稿"}标注` : "就绪");
    } catch (error) {
      message(`读取失败：${error.message}`, true);
    } finally { $("lineSelect").disabled = false; }
  }

  async function refreshList() {
    const response = await fetch("/api/lines", { cache: "no-store" });
    rows = await response.json();
    if (!response.ok) throw new Error(rows.error || response.status);
    const select = $("lineSelect");
    select.replaceChildren();
    rows.forEach((row, i) => {
      const option = document.createElement("option");
      option.value = row.path;
      const mark = row.status === "reviewed" ? "　✓" : row.status === "draft" ? "　·" : row.status === "invalid" ? "　!" : "";
      option.textContent = `${String(i + 1).padStart(2, "0")}　${row.text}${mark}`;
      select.append(option);
    });
    $("summary").textContent = `0 已复核 · 0 草稿 · ${rows.length} 句`;
    if (rows.length) await loadLine((rows.find(r => r.status !== "reviewed") || rows[0]).path);
  }

  async function save(reviewed) {
    if (!current) return;
    const invalid = invalidBoundary();
    if (invalid >= 0) {
      selected = invalid;
      updateSelected();
      return message(anchorWarning(invalid, position(boundaries[invalid])), true);
    }
    if (boundaries.some(boundary => !boundary)) return message("请先标完每个字界，未完成部分已保存在本机浏览器", true);
    const body = { boundaries, reviewed, sha256: current.sha256 };
    const name = current.path;
    $("lineSelect").disabled = $("nextLine").disabled = true;
    $("saveDraft").disabled = $("saveReviewed").disabled = true;
    try {
      const response = await fetch(`/api/line/${encodeURIComponent(current.path)}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), cache: "no-store"
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || response.status);
      localStorage.removeItem(`paperink-align:${name}`);
      const i = rows.findIndex(r => r.path === name);
      rows[i].status = result.status;
      $("lineSelect").options[i].textContent = `${String(i+1).padStart(2,"0")}　${rows[i].text}　${reviewed ? "✓" : "·"}`;
      $("summary").textContent = `${rows.filter(r => r.status === "reviewed").length} 已复核 · ${rows.filter(r => r.status === "draft").length} 草稿 · ${rows.length} 句`;
      message(`${reviewed ? "已复核并保存" : "草稿已保存"} · ${result.path}`);
    } catch (error) {
      message(`保存失败：${error.message}`, true);
    } finally {
      $("lineSelect").disabled = $("saveDraft").disabled = $("saveReviewed").disabled = false;
      $("nextLine").disabled = $("lineSelect").selectedIndex + 1 >= rows.length;
    }
  }

  $("lineSelect").addEventListener("change", e => loadLine(e.target.value));
  $("nextLine").addEventListener("click", () => loadLine(rows[$("lineSelect").selectedIndex+1].path));
  $("prevBoundary").addEventListener("click", () => { selected--; updateSelected(); });
  $("nextBoundary").addEventListener("click", () => { selected++; updateSelected(); });
  $("undoBoundary").addEventListener("click", () => {
    boundaries[selected] = null;
    persistLocal();
    message("已清除当前字界");
    updateSelected();
  });
  $("zoomIn").addEventListener("click", () => { zoom = Math.min(2.4, zoom * 1.15); render(); });
  $("zoomOut").addEventListener("click", () => { zoom = Math.max(.72, zoom / 1.15); render(); });
  $("pointCursor").addEventListener("input", e => chooseCursor(Number(e.target.value)));
  $("ink").addEventListener("click", e => {
    if (!current) return;
    const canvas = e.currentTarget, rect = canvas.getBoundingClientRect();
    const scale = rect.width / current.canvas.width;
    const x = (e.clientX - rect.left) / scale, y = (e.clientY - rect.top) / scale;
    let best = null, distance = Infinity;
    for (const entry of entries) {
      const d = Math.hypot(entry.point.x - x, entry.point.y - y);
      if (d < distance) { distance = d; best = entry.ordinal; }
    }
    if (best == null || distance > 24 / scale) return message("请点在笔迹轨迹附近", true);
    chooseBoundary(best);
  });
  $("ink").addEventListener("keydown", e => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      chooseCursor(cursor + (e.key === "ArrowLeft" ? -1 : 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      chooseBoundary(cursor);
    }
  });
  $("saveDraft").addEventListener("click", () => save(false));
  $("saveReviewed").addEventListener("click", () => save(true));
  window.addEventListener("resize", render);

  refreshList().catch(error => message(`读取句子清单失败：${error.message}`, true));
})();
