// pc-monitor: painel do MEU PC. Sem dependências externas.
// Nomes de processos/grupos vêm do sistema: sempre inseridos com textContent, nunca innerHTML.
"use strict";

const GB = 1024 ** 3;
const SVG = "http://www.w3.org/2000/svg";
const S = {
  history: [], groups: [], slots: {}, latest: null, interval: 2,
  open: new Set(), hover: null, windowMin: 30,
};

// ---------------------------------------------------------------- utilidades
const $ = (sel) => document.querySelector(sel);
function el(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "style") n.style.cssText = v; else n.setAttribute(k, v);
  }
  if (text !== undefined) n.textContent = text;
  return n;
}
function svg(tag, attrs = {}) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}
const fmtBytes = (b) => b >= GB ? `${(b / GB).toFixed(2)} GB` : `${Math.round(b / 1024 ** 2)} MB`;
const fmtPct = (p) => `${p.toFixed(p < 10 ? 1 : 0)}%`;
const color = (g) => `var(--s${S.slots[g] ?? 0})`;
// Ordem da pilha: cinza ("Sistema e outros") na base, depois os slots em ordem fixa.
// A cor segue o grupo, nunca a posição no ranking.
function stackOrder() {
  return [...S.groups].sort((a, b) => (S.slots[a] ?? 0) - (S.slots[b] ?? 0));
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

// ---------------------------------------------------------------- conexão
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("#conn").textContent = "ao vivo"; $("#conn").className = "conn on"; };
  ws.onclose = () => {
    $("#conn").textContent = "desconectado (tentando de novo…)"; $("#conn").className = "conn off";
    setTimeout(connect, 2000);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "hello") {
      S.groups = msg.groups; S.slots = msg.slots; S.interval = msg.interval;
      S.history = msg.history || [];
      S.windowMin = msg.window_min || 30;
      $("#win").textContent = String(S.windowMin);
      buildLegend();
      if (msg.snapshot) render(msg.snapshot);
    } else if (msg.type === "tick") {
      S.history.push(msg.point);
      const cutoff = msg.point.ts - S.windowMin * 60;
      while (S.history.length && S.history[0].ts < cutoff) S.history.shift();
      render(msg.snapshot);
    }
  };
}

// ---------------------------------------------------------------- render
function render(snap) {
  S.latest = snap;
  renderAlerts(snap.alerts || []);
  renderTiles(snap);
  renderOllama(snap.ollama);
  renderCharts();
  renderGroups(snap.groups);
  renderContainers(snap.docker);
  $("#self").textContent = `o monitor usa ${fmtPct(snap.self.cpu)} CPU · ${fmtBytes(snap.self.rss)}`;
}

function renderAlerts(alerts) {
  const box = $("#alerts");
  box.replaceChildren();
  const icons = { critical: "⛔", serious: "⚠", warning: "!" };
  const label = { critical: "Crítico", serious: "Sério", warning: "Atenção" };
  for (const a of alerts) {
    const row = el("div", { class: `alert ${a.level}` });
    row.append(el("span", { class: "icon", "aria-hidden": "true" }, icons[a.level] || "!"),
      el("strong", {}, label[a.level] || a.level), el("span", {}, a.text));
    box.append(row);
  }
  document.title = alerts.length ? `(${alerts.length}) pc-monitor` : "pc-monitor · meu PC";
}

function tile(label, value, detail, ratio, hot) {
  const t = el("div", { class: "tile" + (hot ? " hot" : "") });
  t.append(el("div", { class: "label" }, label), el("div", { class: "value" }, value));
  if (detail) t.append(el("div", { class: "detail" }, detail));
  if (ratio !== null && ratio !== undefined) {
    const bar = el("div", { class: "bar" });
    bar.append(el("span", { style: `width:${Math.min(100, Math.max(0, ratio * 100)).toFixed(1)}%` }));
    t.append(bar);
  }
  return t;
}

function renderTiles(snap) {
  const sys = snap.system, gpu = snap.gpu;
  const keys = new Set((snap.alerts || []).map((a) => a.key));
  const tiles = [
    tile("CPU", fmtPct(sys.cpu_percent), `carga ${sys.load.join(" · ")}${sys.cpu_temp ? ` · ${Math.round(sys.cpu_temp)} °C` : ""}`, sys.cpu_percent / 100, keys.has("cpu")),
    tile("RAM em uso", fmtBytes(sys.mem_used), `de ${fmtBytes(sys.mem_total)} · livre ${fmtBytes(sys.mem_available)}`, sys.mem_used / sys.mem_total, keys.has("ram")),
    tile("Swap", fmtBytes(sys.swap_used), `de ${fmtBytes(sys.swap_total)} · troca ${fmtBytes(sys.swap_io_bps || 0)}/s`, sys.swap_total ? sys.swap_used / sys.swap_total : 0, keys.has("swap")),
  ];
  if (gpu.available) {
    tiles.push(
      tile("GPU", `${gpu.util}%`, `${gpu.name}${gpu.power_w != null ? ` · ${gpu.power_w} W` : ""}`, gpu.util / 100, false),
      tile("VRAM", fmtBytes(gpu.mem_used), `de ${fmtBytes(gpu.mem_total)}`, gpu.mem_used / gpu.mem_total, keys.has("vram")),
      tile("Temp. GPU", `${gpu.temp} °C`, null, gpu.temp / 100, keys.has("gpu_temp")),
    );
  } else {
    tiles.push(tile("GPU", "—", "NVML indisponível", null, false));
  }
  tiles.push(tile("Disco", `${fmtBytes(sys.disk_read_bps)}/s`, `leitura · escrita ${fmtBytes(sys.disk_write_bps)}/s`, null, false));
  $("#tiles").replaceChildren(...tiles);
}

function renderOllama(oll) {
  const box = $("#ollama");
  box.replaceChildren();
  if (!oll.available) { box.append(el("p", { class: "muted" }, "Ollama não respondeu em 127.0.0.1:11434.")); return; }
  if (!oll.models.length) { box.append(el("p", { class: "muted" }, "Nenhum modelo carregado agora.")); return; }
  for (const m of oll.models) {
    const row = el("div", { class: "ollama-row" });
    const exp = m.expires_at ? Math.max(0, Math.round((Date.parse(m.expires_at) - Date.now()) / 1000)) : null;
    row.append(
      el("span", { class: "big" }, m.name),
      el("span", {}, `${fmtBytes(m.size)} no total`),
      el("span", {}, `${fmtBytes(m.size_vram)} na GPU`),
      el("span", {}, m.on_cpu > 0 ? `${fmtBytes(m.on_cpu)} na CPU/RAM ⚠` : "100% na GPU"),
      el("span", {}, `contexto ${m.context_length?.toLocaleString("pt-BR") ?? "?"} tokens`),
      el("span", { class: "muted" }, exp === null ? "" : `descarrega em ${Math.floor(exp / 60)}m${String(exp % 60).padStart(2, "0")}s`),
    );
    const split = el("div", { class: "split", title: "GPU (azul) × CPU/RAM (vermelho)" });
    split.append(el("span", { class: "gpu", style: `flex:${m.size_vram}` }));
    if (m.on_cpu > 0) split.append(el("span", { class: "cpu", style: `flex:${m.on_cpu}` }));
    box.append(row, split);
  }
}

function buildLegend() {
  const lg = $("#legend");
  lg.replaceChildren();
  for (const g of stackOrder().reverse()) {
    const s = el("span"); const i = el("i", { style: `background:${color(g)}` });
    s.append(i, document.createTextNode(g)); lg.append(s);
  }
  const t = el("span"); t.append(el("i", { style: "background:none;border-top:2px dashed var(--text-secondary);height:0;border-radius:0" }), document.createTextNode("total da máquina"));
  lg.append(t);
}

// ---------------------------------------------------------------- gráficos
const CHARTS = [
  { id: "#chart-cpu", key: "cpu", total: "cpu", fmt: (v) => `${v.toFixed(1)}%`, floor: 10 },
  { id: "#chart-ram", key: "ram", total: "ram", fmt: (v) => `${v.toFixed(2)} GB`, floor: 1 },
  { id: "#chart-vram", key: "vram", total: "vram", fmt: (v) => `${v.toFixed(2)} GB`, floor: 1 },
];

function renderCharts() { for (const c of CHARTS) drawChart(c); }

function drawChart(cfg) {
  const fig = $(cfg.id);
  let box = fig.querySelector("svg");
  if (!box) { box = svg("svg", { role: "img" }); fig.append(box); bindHover(fig, box, cfg); }
  const W = box.clientWidth || 800, H = 170, L = 44, R = 8, T = 6, B = 20;
  const pts = S.history;
  box.replaceChildren();
  box.setAttribute("viewBox", `0 0 ${W} ${H}`);
  box.setAttribute("aria-label", fig.querySelector("figcaption").textContent);
  if (pts.length < 2) return;

  const order = stackOrder();
  const tEnd = pts[pts.length - 1].ts, tStart = tEnd - S.windowMin * 60;
  let maxV = cfg.floor;
  for (const p of pts) {
    let sum = 0; for (const g of order) sum += p[cfg.key][g] || 0;
    maxV = Math.max(maxV, sum, p.total[cfg.total] || 0);
  }
  const yMax = niceMax(maxV);
  const x = (t) => L + ((t - tStart) / (tEnd - tStart)) * (W - L - R);
  const y = (v) => T + (1 - v / yMax) * (H - T - B);

  for (let i = 0; i <= 4; i++) {
    const v = (yMax * i) / 4, yy = y(v);
    box.append(svg("line", { class: i ? "gridline" : "baseline", x1: L, x2: W - R, y1: yy, y2: yy }));
    const lab = svg("text", { class: "tick", x: L - 6, y: yy + 4, "text-anchor": "end" });
    lab.textContent = cfg.key === "cpu" ? `${Math.round(v)}%` : v.toFixed(yMax < 4 ? 1 : 0);
    box.append(lab);
  }
  for (const m of [S.windowMin, 20, 10, 0]) {
    if (m > S.windowMin) continue;
    const lab = svg("text", { class: "tick", x: x(tEnd - m * 60), y: H - 4, "text-anchor": m === S.windowMin ? "start" : m === 0 ? "end" : "middle" });
    lab.textContent = m === 0 ? "agora" : `-${m} min`;
    box.append(lab);
  }

  // Áreas empilhadas: cada grupo vai de "base" até "base + valor".
  const base = pts.map(() => 0);
  for (const g of order) {
    const top = pts.map((p, i) => base[i] + (p[cfg.key][g] || 0));
    if (top.every((v, i) => v === base[i])) continue;
    let d = `M${x(pts[0].ts)},${y(top[0])}`;
    for (let i = 1; i < pts.length; i++) d += `L${x(pts[i].ts)},${y(top[i])}`;
    for (let i = pts.length - 1; i >= 0; i--) d += `L${x(pts[i].ts)},${y(base[i])}`;
    box.append(svg("path", { class: "area", d: d + "Z", fill: color(g) }));
    for (let i = 0; i < pts.length; i++) base[i] = top[i];
  }
  let d = "";
  pts.forEach((p, i) => { d += `${i ? "L" : "M"}${x(p.ts)},${y(p.total[cfg.total] || 0)}`; });
  box.append(svg("path", { class: "total", d }));

  if (S.hover !== null && S.hover.chart === cfg.id) drawCross(box, cfg, x, H, T, B);
  box._scale = { x, L, R, W, tStart, tEnd };
}

function nearestIndex(t) {
  let best = 0, bd = Infinity;
  S.history.forEach((p, i) => { const dd = Math.abs(p.ts - t); if (dd < bd) { bd = dd; best = i; } });
  return best;
}

function drawCross(box, cfg, x, H, T, B) {
  const p = S.history[S.hover.index];
  if (!p) return;
  box.append(svg("line", { class: "cross", x1: x(p.ts), x2: x(p.ts), y1: T, y2: H - B }));
}

function bindHover(fig, box, cfg) {
  const tip = $("#tooltip");
  box.addEventListener("pointermove", (ev) => {
    const sc = box._scale; if (!sc) return;
    const r = box.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * sc.W;
    const t = sc.tStart + ((px - sc.L) / (sc.W - sc.L - sc.R)) * (sc.tEnd - sc.tStart);
    const idx = nearestIndex(t);
    S.hover = { chart: cfg.id, index: idx };
    drawChart(cfg);
    const p = S.history[idx];
    tip.replaceChildren(el("div", { class: "t" }, new Date(p.ts * 1000).toLocaleTimeString("pt-BR")));
    const tot = el("div", { class: "row" });
    tot.append(el("span", { class: "key", style: "background:var(--text-secondary)" }), el("b", {}, cfg.fmt(p.total[cfg.total] || 0)), el("span", { class: "name" }, "total da máquina"));
    tip.append(tot);
    for (const g of stackOrder().reverse()) {
      const v = p[cfg.key][g] || 0;
      if (v < (cfg.key === "cpu" ? 0.05 : 0.005)) continue;
      const row = el("div", { class: "row" });
      row.append(el("span", { class: "key", style: `background:${color(g)}` }), el("b", {}, cfg.fmt(v)), el("span", { class: "name" }, g));
      tip.append(row);
    }
    tip.hidden = false;
    const tx = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${tx}px`; tip.style.top = `${ev.clientY + 14}px`;
  });
  box.addEventListener("pointerleave", () => { S.hover = null; tip.hidden = true; drawChart(cfg); });
}

// ---------------------------------------------------------------- tabelas
function renderGroups(groups) {
  const tb = $("#groups tbody");
  tb.replaceChildren();
  for (const g of groups) {
    const tr = el("tr", { class: "group" + (S.open.has(g.name) ? " open" : ""), tabindex: "0" });
    const name = el("td"); name.append(el("span", { class: "sw", style: `background:${color(g.name)}` }), document.createTextNode(g.name));
    tr.append(name, el("td", { class: "num" }, fmtPct(g.cpu)), el("td", { class: "num" }, fmtBytes(g.rss)),
      el("td", { class: "num" }, g.vram ? fmtBytes(g.vram) : "—"), el("td", { class: "num" }, String(g.nprocs)));
    const toggle = () => { S.open.has(g.name) ? S.open.delete(g.name) : S.open.add(g.name); renderGroups(S.latest.groups); };
    tr.addEventListener("click", toggle);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
    tb.append(tr);
    if (!S.open.has(g.name)) continue;
    for (const p of g.procs) {
      const pr = el("tr", { class: "proc" });
      const c = el("td");
      c.append(document.createTextNode(`${p.pid} · ${p.name} · ${p.user ?? "?"}${p.container ? ` · container ${p.container}` : ""} · ${p.threads} threads`), el("br"), el("span", { class: "cmd" }, p.cmd || "(sem acesso à linha de comando)"));
      pr.append(c, el("td", { class: "num" }, fmtPct(p.cpu)), el("td", { class: "num" }, fmtBytes(p.rss)), el("td", { class: "num" }, p.vram ? fmtBytes(p.vram) : "—"), el("td"));
      tb.append(pr);
    }
    if (g.nprocs > g.procs.length) {
      const more = el("tr", { class: "proc" }); more.append(el("td", { colspan: "5" }, `… e mais ${g.nprocs - g.procs.length} processos menores`)); tb.append(more);
    }
  }
}

function renderContainers(docker) {
  const st = $("#docker-status"), tb = $("#containers tbody");
  const msgs = {
    ok: "",
    "sem permissão": "· sem permissão no Docker: veja a seção \"Acesso ao Docker\" do README",
    "indisponível": "· Docker não está rodando",
  };
  st.textContent = msgs[docker.status] ?? `· ${docker.status}`;
  tb.replaceChildren();
  if (!docker.containers.length) {
    const tr = el("tr"); tr.append(el("td", { colspan: "6", class: "muted" }, docker.status === "ok" ? "Nenhum container rodando." : "Sem dados dos containers.")); tb.append(tr);
    return;
  }
  for (const c of docker.containers) {
    const tr = el("tr");
    tr.append(el("td", {}, c.name), el("td", {}, [c.project, c.service].filter(Boolean).join(" / ") || "—"), el("td", {}, c.status),
      el("td", { class: "num" }, fmtPct(c.cpu)), el("td", { class: "num" }, fmtBytes(c.rss)), el("td", { class: "num" }, String(c.nprocs)));
    tb.append(tr);
  }
}

// ---------------------------------------------------------------- exportar JSON
// Baixa o que está na tela agora: último snapshot (cards, IA, grupos, processos, containers,
// alertas) + o histórico da janela dos gráficos. Tudo é gerado no navegador, sem enviar a lugar nenhum.
$("#export").addEventListener("click", () => {
  if (!S.latest) return;
  const payload = {
    exported_at: new Date().toISOString(),
    window_min: S.windowMin,
    interval_s: S.interval,
    snapshot: S.latest,
    history: S.history,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: `pc-monitor-${new Date().toISOString().replace(/[:.]/g, "-")}.json` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

// ---------------------------------------------------------------- tema e início
$("#theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("pcm-theme", root.dataset.theme);
});
const saved = localStorage.getItem("pcm-theme"); if (saved) document.documentElement.dataset.theme = saved;
window.addEventListener("resize", renderCharts);
connect();
