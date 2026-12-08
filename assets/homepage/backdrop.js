// The homepage hero's animated backdrop: a field of small forest plots. Their studies come and go,
// each a square (sized by its weight) on its confidence interval, and each plot's pooled estimate,
// a dashed line over a diamond, glides to the weighted mean of the studies it has. It's faint
// behind the name and tagline, paused out of view, and still with reduced motion.
(() => {
  "use strict";

  const hero = document.querySelector(".gd-hero");
  if (!hero) return;
  const canvas = document.createElement("canvas");
  canvas.id = "gdh-backdrop";
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  hero.prepend(canvas);

  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const root = document.documentElement;
  const isDark = () => root.classList.contains("quarto-dark") || document.body.classList.contains("quarto-dark");

  const rand = (lo, hi) => lo + Math.random() * (hi - lo);
  const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const smooth = (lo, hi, x) => {
    const k = clamp((x - lo) / (hi - lo), 0, 1);
    return k * k * (3 - 2 * k);
  };

  // The canvas's size (in CSS pixels); the name and tagline's box in it, which is kept clear; and
  // the page's text over it (the lead, the calls to action, the numbers and the sidebar), kept
  // nearly so
  let W = 0;
  let H = 0;
  let dpr = 1;
  const focus = { left: 0, right: 0, top: 0, bottom: 0 };
  let texts = [];
  const TEXTS = ["#quarto-document-content > p:first-of-type", ".gdh-cta", ".gdh-stats", "#quarto-margin-sidebar"];

  // How much of a thing to draw at a point: less near the name and tagline, and over text
  const gap = (r, x, y) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
  const clearing = (x, y, over = 0.3) => {
    let k = 0.08 + 0.92 * smooth(0, 120, gap(focus, x, y));
    for (const r of texts) k = Math.min(k, over + (1 - over) * smooth(0, 110, gap(r, x, y)));
    return k;
  };

  function layout() {
    const box = hero.getBoundingClientRect();
    const nav = document.getElementById("quarto-header");
    const navHeight = nav ? nav.offsetHeight : 0;
    const heroTop = box.top + window.scrollY;
    // From under the navbar to below the hero (where it fades out), across the page
    const top = navHeight - heroTop;
    const width = root.clientWidth;
    const height = Math.round(heroTop - navHeight + box.height + Math.min(340, window.innerHeight * 0.4));
    canvas.style.left = `${-box.left}px`;
    canvas.style.top = `${top}px`;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const parts = Array.from(hero.querySelectorAll(".gd-hero-logo, .gd-hero-name, .gd-hero-tagline"))
      .map((el) => el.getBoundingClientRect())
      .filter((r) => r.width > 0 && r.height > 0);
    if (parts.length > 0) {
      focus.left = Math.min(...parts.map((r) => r.left));
      focus.right = Math.max(...parts.map((r) => r.right));
      focus.top = Math.min(...parts.map((r) => r.top)) - box.top - top;
      focus.bottom = Math.max(...parts.map((r) => r.bottom)) - box.top - top;
    } else {
      focus.left = width * 0.3;
      focus.right = width * 0.7;
      focus.top = height * 0.2;
      focus.bottom = height * 0.6;
    }
    texts = TEXTS.map((selector) => document.querySelector(selector))
      .filter((el) => el !== null)
      .map((el) => el.getBoundingClientRect())
      .filter((r) => r.width > 0 && r.height > 0)
      .map((r) => ({ left: r.left, right: r.right, top: r.top - box.top - top, bottom: r.bottom - box.top - top }));

    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const resized = Math.abs(width - W) > W * 0.1 || Math.abs(height - H) > H * 0.1;
    if (width !== W || height !== H || ratio !== dpr) {
      W = width;
      H = height;
      dpr = ratio;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    return resized;
  }

  /* ── The forest plots ──────────────────────────────────────────────────────────────────────── */

  // A plot's size, its rows (one study each) and their height; the effects' range across a plot's
  // width; how long a study lasts, and the pause before another takes its row
  const PW = 200;
  const PGAP = 44;
  const ROWS = 7;
  const RH = 17;
  const PH = ROWS * RH + 34;
  const XMIN = -1.6;
  const XMAX = 1.0;
  const LIFE = [7, 16];
  const FADE_IN = 1.2;
  const FADE_OUT = 1.8;
  const PAUSE = [0.6, 2.4];

  let plots = [];

  // A study for a plot: its effect drawn around the plot's mean, with heterogeneity and its own
  // sampling error
  function study(plot, born) {
    const se = rand(0.07, 0.36);
    return {
      y: plot.mu + plot.tau * normal() + se * normal(),
      se,
      born,
      life: rand(...LIFE),
    };
  }

  function init(t) {
    plots = [];
    const cols = Math.ceil(W / (PW + PGAP)) + 1;
    const rows = Math.ceil(H / (PH + PGAP)) + 1;
    // (The grid's columns are staggered, and it's centred on the page)
    const left = (W - (cols * (PW + PGAP) - PGAP)) / 2;
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const plot = {
          x: left + c * (PW + PGAP),
          y: r * (PH + PGAP) - (c % 2 ? PH / 2 : 0) + 10,
          mu: rand(-0.75, 0.2),
          tau: rand(0.05, 0.3),
          slots: [],
          pooled: null,
        };
        // (As if they'd been running: each row partway through a study's life)
        for (let s = 0; s < ROWS; s++) {
          const st = study(plot, 0);
          st.born = t - rand(FADE_IN, st.life - 0.5);
          plot.slots.push(st);
        }
        plots.push(plot);
      }
    }
  }

  // How much of a study shows at a time: fading in, then out at the end of its life
  const presence = (st, t) => {
    const age = t - st.born;
    if (age < 0 || age > st.life) return 0;
    return smooth(0, FADE_IN, age) * (1 - smooth(st.life - FADE_OUT, st.life, age));
  };

  let lastT = null;

  function draw(t) {
    const dt = lastT === null ? 0 : clamp(t - lastT, 0, 0.1);
    lastT = t;
    const dark = isDark();
    const ink = dark ? "143,196,238" : "31,119,180";
    const summary = dark ? "90,169,230" : "30,96,145";
    const axis = dark ? "230,232,236" : "40,44,52";
    const orange = "224,112,32";

    for (const plot of plots) {
      if (plot.x > W || plot.x + PW < 0 || plot.y > H || plot.y + PH < 0) continue;
      const sx = (v) => plot.x + ((clamp(v, XMIN, XMAX) - XMIN) / (XMAX - XMIN)) * PW;
      const cx = plot.x + PW / 2;
      const cy = plot.y + PH / 2;
      const fade = clearing(cx, cy, 0.25);
      if (fade < 0.02) continue;

      // Studies whose time is up give way, after a pause, to new ones
      for (let s = 0; s < ROWS; s++) {
        const st = plot.slots[s];
        if (t - st.born > st.life) plot.slots[s] = study(plot, t + rand(...PAUSE));
      }

      // The pooled estimate: the inverse-variance weighted mean of the studies showing, glided to
      let sw = 0;
      let swy = 0;
      for (const st of plot.slots) {
        const w = presence(st, t) / (st.se * st.se + plot.tau * plot.tau);
        sw += w;
        swy += w * st.y;
      }
      if (sw > 0) {
        const target = swy / sw;
        const se = Math.sqrt(1 / sw);
        if (plot.pooled === null) plot.pooled = { y: target, se };
        const k = 1 - Math.exp(-dt * 1.6);
        plot.pooled.y += (target - plot.pooled.y) * k;
        plot.pooled.se += (se - plot.pooled.se) * k;
      }

      const top = plot.y + 4;
      const bottom = plot.y + ROWS * RH + 6;

      // The line of no effect
      ctx.strokeStyle = `rgba(${axis},${(dark ? 0.22 : 0.18) * fade})`;
      ctx.lineWidth = 1;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(sx(0), top);
      ctx.lineTo(sx(0), plot.y + PH - 4);
      ctx.stroke();

      // The studies: a confidence interval, and a square sized by its weight
      for (let s = 0; s < ROWS; s++) {
        const st = plot.slots[s];
        const a = presence(st, t) * fade;
        if (a < 0.01) continue;
        const y = plot.y + 10 + s * RH;
        const lo = sx(st.y - 1.96 * st.se);
        const hi = sx(st.y + 1.96 * st.se);
        ctx.strokeStyle = `rgba(${ink},${(dark ? 0.5 : 0.42) * a})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(lo, y);
        ctx.lineTo(hi, y);
        ctx.stroke();
        const size = clamp(2.5 / st.se, 3, 11);
        ctx.fillStyle = `rgba(${ink},${(dark ? 0.62 : 0.5) * a})`;
        ctx.fillRect(sx(st.y) - size / 2, y - size / 2, size, size);
      }

      if (plot.pooled === null) continue;

      // The pooled estimate: a dashed line through the studies, over its diamond
      const px = sx(plot.pooled.y);
      ctx.strokeStyle = `rgba(${orange},${(dark ? 0.6 : 0.5) * fade})`;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      const dy = plot.y + ROWS * RH + 18;
      const half = Math.max(4, sx(plot.pooled.y + 1.96 * plot.pooled.se) - px);
      ctx.fillStyle = `rgba(${summary},${(dark ? 0.6 : 0.5) * fade})`;
      ctx.beginPath();
      ctx.moveTo(px - half, dy);
      ctx.lineTo(px, dy - 6);
      ctx.lineTo(px + half, dy);
      ctx.lineTo(px, dy + 6);
      ctx.closePath();
      ctx.fill();
    }
  }

  /* ── Running it ────────────────────────────────────────────────────────────────────────────── */

  let t = 0;
  let last = 0;
  let frame = 0;
  let inView = true;
  let ready = false;

  function paint() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    draw(t);
  }

  const running = () => inView && !motion.matches && !document.hidden;

  function tick(now) {
    frame = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
    last = now;
    t += dt;
    paint();
    if (running()) frame = requestAnimationFrame(tick);
  }

  function start() {
    if (!ready) return;
    if (running()) {
      if (frame === 0) {
        last = 0;
        frame = requestAnimationFrame(tick);
      }
    } else {
      // (Still: one frame, as it is)
      if (frame !== 0) cancelAnimationFrame(frame);
      frame = 0;
      paint();
    }
  }

  let pending = 0;
  function refit() {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => {
      if (layout() || !ready) {
        init(t);
        lastT = null;
      }
      ready = true;
      canvas.classList.add("gdh-on");
      start();
    });
  }

  t = 20;
  refit();
  if ("ResizeObserver" in window) new ResizeObserver(refit).observe(hero);
  window.addEventListener("resize", refit);
  motion.addEventListener("change", start);
  document.addEventListener("visibilitychange", start);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      inView = entries[entries.length - 1].isIntersecting;
      start();
    }).observe(canvas);
  }
  // (A theme's toggle: redrawn at once, if it's still)
  new MutationObserver(() => {
    if (!running()) paint();
  }).observe(root, { attributes: true, attributeFilter: ["class", "data-bs-theme"] });
})();
