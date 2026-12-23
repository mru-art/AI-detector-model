/* Hand-built SVG charts for the dashboard. Marks follow the data-viz spec: thin bars (<= 24px, 4px rounded
   data end, 2px gaps), 2px lines, 8px end dots with a surface ring, recessive hairline grid, one tooltip
   per chart, and a table view for every chart so nothing depends on hover or colour alone. */

import { useLayoutEffect, useRef, useState } from "react";

const SOFT = { fill: "var(--c-soft)" };
const SURFACE = "var(--c-raised)";
const GAP = 2;

export function useWidth() {
  const ref = useRef(null);
  const [w, setW] = useState(640);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const set = (v) => setW(Math.max(260, Math.floor(v)));
    set(el.getBoundingClientRect().width);
    const ro = new ResizeObserver(([e]) => set(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export function niceMax(v) {
  if (v <= 4) return 4;
  const pow = 10 ** Math.floor(Math.log10(v));
  const n = v / pow;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * pow;
}

const tickLabel = (v) => (v >= 10000 ? `${Math.round(v / 1000)}K` : String(Math.round(v * 10) / 10));

// --------------------------------------------------------------------------- shared pieces
function Tip({ tip, width }) {
  if (!tip) return null;
  return (
    <div
      role="tooltip"
      className="pointer-events-none absolute z-10 w-max max-w-[230px] -translate-x-1/2 -translate-y-full rounded-xl border border-line bg-bg px-3 py-2 text-sm shadow-lg"
      style={{ left: Math.min(Math.max(tip.x, 100), width - 100), top: Math.max(tip.y - 10, 84) }}
    >
      <p className="mb-1 text-soft">{tip.title}</p>
      {tip.rows.map((r) => (
        <p key={r.name} className="flex items-center gap-2">
          {r.color && <span className="h-0.5 w-3 shrink-0 rounded" style={{ background: r.color }} aria-hidden="true" />}
          <strong className="font-semibold">{r.value}</strong>
          <span className="text-soft">{r.name}</span>
        </p>
      ))}
    </div>
  );
}

export function Legend({ items }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
      {items.map((i) => (
        <li key={i.name} className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-[3px]" style={{ background: i.color }} aria-hidden="true" />
          {i.name}
        </li>
      ))}
    </ul>
  );
}

export function EmptyChart({ children = "Nothing to show yet.", height = 160 }) {
  return (
    <div className="grid place-items-center rounded-xl border border-dashed border-line text-sm text-soft" style={{ height }}>
      {children}
    </div>
  );
}

function useActive(n, onLast) {
  const [active, setActive] = useState(null);
  const onKeyDown = (e) => {
    if (e.key === "ArrowRight") setActive((a) => Math.min(n - 1, (a ?? -1) + 1));
    else if (e.key === "ArrowLeft") setActive((a) => Math.max(0, (a ?? n) - 1));
    else if (e.key === "Home") setActive(0);
    else if (e.key === "End") setActive(n - 1);
    else if (e.key === "Escape") setActive(null);
    else return;
    e.preventDefault();
  };
  return { active, setActive, onKeyDown, onFocus: () => setActive((a) => a ?? onLast), onBlur: () => setActive(null) };
}

// --------------------------------------------------------------------------- columns (plain or stacked)
const topRounded = (x, y, w, h, r) => {
  r = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
};

/** items: [{ label, xLabel, segments: [{ name, value, color }] }]  (segments run bottom to top) */
export function ColumnChart({ items, height = 220, ariaLabel }) {
  const [ref, w] = useWidth();
  const { active, setActive, ...keys } = useActive(items.length, items.length - 1);
  const m = { l: 36, r: 6, t: 10, b: 26 };
  const pw = w - m.l - m.r;
  const ph = height - m.t - m.b;
  const base = m.t + ph;
  const totals = items.map((it) => it.segments.reduce((s, g) => s + g.value, 0));
  const max = niceMax(Math.max(0, ...totals));
  const band = pw / items.length;
  const bw = Math.min(24, Math.max(3, band - 4));
  const every = Math.max(1, Math.ceil(52 / band));

  const bars = items.map((it, i) => {
    const x = m.l + band * i + (band - bw) / 2;
    const live = it.segments.filter((s) => s.value > 0);
    let y = base;
    const parts = live.map((s, k) => {
      let h = (s.value / max) * ph;
      if (k > 0) h = Math.max(2, h - GAP);
      const y0 = y - h - (k > 0 ? GAP : 0);
      y = y0;
      return { ...s, x, y: y0, h, top: k === live.length - 1 };
    });
    return { x, parts, top: y };
  });

  const act = active != null ? bars[active] : null;
  const tip = act && {
    x: m.l + band * active + band / 2,
    y: act.top,
    title: items[active].label,
    rows: [...items[active].segments].reverse().map((s) => ({ name: s.name, value: s.value.toLocaleString(), color: s.color })),
  };

  return (
    <div ref={ref} className="relative">
      <svg
        width={w} height={height} role="img" aria-label={ariaLabel} tabIndex={0}
        className="block touch-pan-y rounded-lg" onPointerLeave={() => setActive(null)} onKeyDown={keys.onKeyDown}
        onFocus={keys.onFocus} onBlur={keys.onBlur}
      >
        {[0, max / 2, max].map((t) => {
          const y = m.t + ph - (t / max) * ph;
          return (
            <g key={t}>
              <line x1={m.l} x2={w - m.r} y1={y} y2={y} stroke={t === 0 ? "var(--viz-axis)" : "var(--c-line)"} strokeWidth="1" />
              <text x={m.l - 8} y={y + 4} textAnchor="end" fontSize="12" style={SOFT}>{tickLabel(t)}</text>
            </g>
          );
        })}
        {bars.map((b, i) => (
          <g key={i} opacity={active == null || active === i ? 1 : 0.55}>
            {b.parts.map((p) =>
              p.top ? (
                <path key={p.name} d={topRounded(p.x, p.y, bw, p.h, 4)} fill={p.color} />
              ) : (
                <rect key={p.name} x={p.x} y={p.y} width={bw} height={p.h} fill={p.color} />
              )
            )}
          </g>
        ))}
        {items.map((it, i) =>
          i % every === 0 || i === items.length - 1 ? (
            i === items.length - 1 && i % every !== 0 && (i % every) * band < 60 ? null : (
              <text key={i} x={m.l + band * i + band / 2} y={height - 6} textAnchor="middle" fontSize="12" style={SOFT}>
                {it.xLabel}
              </text>
            )
          ) : null
        )}
        {items.map((_, i) => (
          <rect key={i} x={m.l + band * i} y={m.t} width={band} height={ph} fill="transparent" onPointerEnter={() => setActive(i)} onPointerMove={() => setActive(i)} />
        ))}
      </svg>
      <Tip tip={tip} width={w} />
    </div>
  );
}

// --------------------------------------------------------------------------- lines
/** points: [{ label, xTick, values: [..] }]  series: [{ name, color, fmt }] */
export function LineChart({ points, series, height = 220, yMax, fmtY = tickLabel, area = false, refLine, ariaLabel }) {
  const [ref, w] = useWidth();
  const n = points.length;
  const { active, setActive, ...keys } = useActive(n, n - 1);
  const m = { l: 40, r: 56, t: 12, b: 26 };
  const pw = w - m.l - m.r;
  const ph = height - m.t - m.b;
  const peak = Math.max(0, ...points.flatMap((p) => p.values.filter((v) => v != null)), refLine?.value ?? 0);
  const max = yMax ?? niceMax(peak * 1.05);
  const X = (i) => m.l + (n === 1 ? 0 : (i / (n - 1)) * pw);
  const Y = (v) => m.t + ph - (Math.min(v, max) / max) * ph;
  const base = m.t + ph;

  if (n < 2) return <EmptyChart height={height}>Not enough data to draw a line yet.</EmptyChart>;

  const path = (k) => points.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(p.values[k]).toFixed(1)}`).join("");
  const ends = series.map((_, k) => ({ x: X(n - 1), y: Y(points[n - 1].values[k]) }));
  const crowded = ends.length > 1 && Math.min(...ends.slice(1).map((e, j) => Math.abs(e.y - ends[j].y))) < 15;
  const xTicks = [0, Math.round((n - 1) / 3), Math.round(((n - 1) * 2) / 3), n - 1].filter((v, i, a) => a.indexOf(v) === i);

  const tip = active != null && {
    x: X(active),
    y: Math.min(...series.map((_, k) => Y(points[active].values[k]))),
    title: points[active].label,
    rows: series.map((s, k) => ({ name: s.name, value: (s.fmt ?? String)(points[active].values[k]), color: s.color })),
  };

  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    setActive(Math.max(0, Math.min(n - 1, Math.round(((e.clientX - r.left) / pw) * (n - 1)))));
  };

  return (
    <div ref={ref} className="relative">
      <svg
        width={w} height={height} role="img" aria-label={ariaLabel} tabIndex={0} className="block touch-pan-y rounded-lg"
        onPointerLeave={() => setActive(null)} onKeyDown={keys.onKeyDown} onFocus={keys.onFocus} onBlur={keys.onBlur}
      >
        {[0, max / 2, max].map((t) => (
          <g key={t}>
            <line x1={m.l} x2={m.l + pw} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? "var(--viz-axis)" : "var(--c-line)"} strokeWidth="1" />
            <text x={m.l - 8} y={Y(t) + 4} textAnchor="end" fontSize="12" style={SOFT}>{fmtY(t)}</text>
          </g>
        ))}
        {xTicks.map((i, j) => (
          <text key={i} x={X(i)} y={height - 6} textAnchor={j === 0 ? "start" : j === xTicks.length - 1 ? "end" : "middle"} fontSize="12" style={SOFT}>
            {points[i].xTick}
          </text>
        ))}
        {area && series.length === 1 && (
          <path d={`${path(0)}L${X(n - 1)},${base}L${X(0)},${base}Z`} fill={series[0].color} opacity="0.1" />
        )}
        {refLine && (
          <g>
            <line x1={m.l} x2={m.l + pw} y1={Y(refLine.value)} y2={Y(refLine.value)} stroke="var(--c-soft)" strokeWidth="1.5" strokeDasharray="6 4" />
            <text x={m.l + pw - 2} y={Y(refLine.value) - 6} textAnchor="end" fontSize="12" style={SOFT}>{refLine.label}</text>
          </g>
        )}
        {series.map((s, k) => (
          <path key={s.name} d={path(k)} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {active != null && <line x1={X(active)} x2={X(active)} y1={m.t} y2={base} stroke="var(--c-soft)" strokeWidth="1" />}
        {series.map((s, k) => {
          const i = active ?? n - 1;
          return <circle key={s.name} cx={X(i)} cy={Y(points[i].values[k])} r="4.5" fill={s.color} stroke={SURFACE} strokeWidth="2" />;
        })}
        {!crowded && active == null &&
          series.map((s, k) => (
            <text key={s.name} x={ends[k].x + 12} y={ends[k].y + 4} fontSize="12" fontWeight="600" style={{ fill: "var(--c-ink)" }}>
              {(s.fmt ?? String)(points[n - 1].values[k])}
            </text>
          ))}
        <rect x={m.l} y={m.t} width={pw} height={ph} fill="transparent" onPointerMove={onMove} onPointerEnter={onMove} />
      </svg>
      <Tip tip={tip || null} width={w} />
    </div>
  );
}

// --------------------------------------------------------------------------- one whole split into parts
/** The tall segmented bar: widths are proportional, each block prints its share when it has room. */
export function ShareBar({ parts, ariaLabel }) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState(null);
  const total = parts.reduce((s, p) => s + p.value, 0);
  if (!total) return <EmptyChart height={28}>No analyses yet.</EmptyChart>;
  let offset = 0;
  const live = parts.filter((p) => p.value > 0).map((p) => {
    const share = p.value / total;
    const start = offset;
    offset += share;
    return { ...p, share, center: (start + share / 2) * w };
  });
  return (
    <div ref={ref} className="relative">
      <div role="img" aria-label={ariaLabel} className="flex h-7 gap-0.5" onPointerLeave={() => setTip(null)}>
        {live.map((p) => (
          <div
            key={p.name}
            className="flex items-center rounded px-2 text-sm font-semibold text-white"
            style={{ flexGrow: p.value, flexBasis: 0, background: p.color }}
            onPointerEnter={() => setTip({ x: p.center, y: 0, title: p.name, rows: [{ name: `${Math.round(p.share * 100)}% of analyses`, value: p.value.toLocaleString(), color: p.color }] })}
          >
            {p.share >= 0.15 ? `${Math.round(p.share * 100)}%` : ""}
          </div>
        ))}
      </div>
      <Tip tip={tip && { ...tip, y: 96 }} width={w} />
    </div>
  );
}

// --------------------------------------------------------------------------- meter
const SEVERITY = ["var(--viz-ops)", "#fbb315", "#dc3c3d"];
const SEVERITY_WORD = ["", "High", "Critical"];

export function Meter({ label, percent, detail }) {
  const level = percent >= 90 ? 2 : percent >= 70 ? 1 : 0;
  const fill = SEVERITY[level];
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <p className="font-semibold">{label}</p>
        <p className="text-sm">
          {SEVERITY_WORD[level] && <span className="mr-2 text-soft">{SEVERITY_WORD[level]}</span>}
          <strong className="text-base font-semibold">{Math.round(percent)}%</strong>
        </p>
      </div>
      <div
        role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(percent)}
        className="mt-2 h-2.5 overflow-hidden rounded-full"
        style={{ background: `color-mix(in oklab, ${fill} 22%, ${SURFACE})` }}
      >
        <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.min(100, percent)}%`, background: fill }} />
      </div>
      {detail && <p className="mt-1.5 text-sm text-soft">{detail}</p>}
    </div>
  );
}

// --------------------------------------------------------------------------- card with table view
export function DataTable({ columns, rows }) {
  return (
    <div className="max-h-72 overflow-auto rounded-xl border border-line">
      <table className="w-full text-left text-sm">
        <thead className="sticky top-0 bg-raised text-soft">
          <tr>{columns.map((c) => <th key={c} className="px-3 py-2 font-medium">{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-line">
              {r.map((cell, j) => <td key={j} className="px-3 py-1.5">{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ChartCard({ title, subtitle, legend, table, loading, className = "", children }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <section className={`min-w-0 rounded-[28px] border border-line bg-raised p-6 sm:p-7 ${className}`}>
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-xl font-bold tracking-tight">{title}</h3>
          {subtitle && <p className="mt-1 text-sm text-soft">{subtitle}</p>}
        </div>
        {table && (
          <button
            type="button" aria-pressed={asTable} onClick={() => setAsTable((v) => !v)}
            className="shrink-0 rounded-full border border-line px-3.5 py-1.5 text-sm font-medium transition-colors hover:bg-bg"
          >
            {asTable ? "Show chart" : "Show table"}
          </button>
        )}
      </div>
      {legend && !asTable && <div className="mt-4">{legend}</div>}
      <div className={`mt-4 transition-opacity ${loading ? "opacity-60" : ""}`}>
        {asTable && table ? <DataTable {...table} /> : children}
      </div>
    </section>
  );
}
