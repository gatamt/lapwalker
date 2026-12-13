// Small line charts of the training's numbers, one per value in metrics.jsonl. Plain canvas 2D: the raw values
// as a thin line, a running mean over 10 iterations on top, and an optional goal as a dashed line.

const SMOOTH = 10;

export function formatNumber(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return '-';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return x.toExponential(2);
  if (a >= 1000) return Math.round(x).toLocaleString('en-US');
  if (a >= 100) return x.toFixed(1);
  if (a >= 1) return x.toFixed(3);
  return x.toPrecision(3);
}

export class Chart {
  constructor(parent, { title, unit = '', about = '', goal = null }) {
    this.el = document.createElement('div');
    this.el.className = 'chart';
    if (about) this.el.title = about;
    this.el.innerHTML = '<div class="chart-head"><span class="chart-title"></span><span class="chart-value"></span></div><canvas></canvas>';
    this.el.querySelector('.chart-title').textContent = unit ? `${title} (${unit})` : title;
    this.valueEl = this.el.querySelector('.chart-value');
    this.canvas = this.el.querySelector('canvas');
    this.goal = goal;
    this.points = [];
    parent.appendChild(this.el);
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  set(points) {
    this.points = points;
    const last = points.length ? points[points.length - 1][1] : null;
    this.valueEl.textContent = formatNumber(last);
    this.draw();
  }

  draw() {
    const { canvas, points } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (points.length < 2) return;

    const smooth = runningMean(points);
    let lo = Infinity, hi = -Infinity;
    for (const [, v] of points) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (this.goal !== null) { lo = Math.min(lo, this.goal.value); hi = Math.max(hi, this.goal.value); }
    if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
    const pad = 0.08 * (hi - lo);
    lo -= pad; hi += pad;
    const x0 = points[0][0], x1 = points[points.length - 1][0];
    const left = 38, right = w - 4, top = 4, bottom = h - 4;
    const X = (x) => left + (right - left) * (x - x0) / Math.max(x1 - x0, 1);
    const Y = (y) => bottom - (bottom - top) * (y - lo) / (hi - lo);

    g.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
    g.fillStyle = '#6e7781';
    g.textBaseline = 'top';
    g.fillText(formatNumber(hi), 0, top);
    g.textBaseline = 'bottom';
    g.fillText(formatNumber(lo), 0, bottom);
    g.strokeStyle = '#262d37';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(left, top); g.lineTo(left, bottom); g.lineTo(right, bottom);
    g.stroke();

    if (this.goal !== null) {
      g.strokeStyle = '#3fb950';
      g.setLineDash([4, 3]);
      g.beginPath();
      g.moveTo(left, Y(this.goal.value)); g.lineTo(right, Y(this.goal.value));
      g.stroke();
      g.setLineDash([]);
    }
    line(g, points, X, Y, 'rgba(140, 200, 255, 0.35)', 1);
    line(g, smooth, X, Y, '#8cc8ff', 1.6);
  }
}

function line(g, points, X, Y, colour, width) {
  g.strokeStyle = colour;
  g.lineWidth = width;
  g.beginPath();
  points.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
  g.stroke();
}

function runningMean(points) {
  const out = [];
  let sum = 0;
  points.forEach(([x, y], i) => {
    sum += y;
    if (i >= SMOOTH) sum -= points[i - SMOOTH][1];
    out.push([x, sum / Math.min(i + 1, SMOOTH)]);
  });
  return out;
}
