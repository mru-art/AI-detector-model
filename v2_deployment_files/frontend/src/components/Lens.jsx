import { useEffect, useMemo, useRef } from "react";
import { useReducedMotion } from "framer-motion";
import { useTheme } from "../hooks/Theme.jsx";

// Pigments for the generated "painting": softer in light, more luminous in dark.
const PIGMENTS = {
  light: ["#2236a8", "#a8322d", "#c99a2e", "#2b7a6d", "#6b4a8f", "#d9d4c4", "#1f4e79", "#b5603a"],
  dark: ["#5566e0", "#d4506a", "#dcae42", "#34ad96", "#9a6ed6", "#343a5c", "#4a8acb", "#d88248"],
};

function rng(seed) {
  // mulberry32: a small deterministic generator, so the painting is identical on every load
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function Strokes({ pigments }) {
  const strokes = useMemo(() => {
    const r = rng(1887);
    return Array.from({ length: 90 }, () => {
      const x = r() * 1600;
      const y = r() * 900;
      const dx = (r() - 0.4) * 520;
      const dy = (r() - 0.5) * 220;
      return {
        d: `M${x} ${y} C ${x + dx * 0.3} ${y + dy * 1.4}, ${x + dx * 0.7} ${y - dy}, ${x + dx} ${y + dy}`,
        w: 14 + r() * 70,
        i: Math.floor(r() * 8),
        o: 0.45 + r() * 0.5,
      };
    });
  }, []);
  return (
    <svg viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" className="absolute inset-0 h-full w-full" aria-hidden="true">
      <rect width="1600" height="900" style={{ fill: "var(--paint-base)" }} />
      {strokes.map((s, i) => (
        <path key={i} d={s.d} stroke={pigments[s.i]} strokeWidth={s.w} strokeLinecap="round" fill="none" opacity={s.o} />
      ))}
    </svg>
  );
}

/**
 * A painting with a lens over it. Inside the lens the same picture is shown as the
 * model meets it: greyscale pixels on a grid.
 */
export default function Lens({ children }) {
  const root = useRef(null);
  const reduce = useReducedMotion();
  const { theme } = useTheme();
  const dark = theme === "dark";
  const pigments = PIGMENTS[dark ? "dark" : "light"];

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    const set = (x, y) => {
      el.style.setProperty("--x", `${x}px`);
      el.style.setProperty("--y", `${y}px`);
    };
    const rect = () => el.getBoundingClientRect();
    let { width, height } = rect();
    set(width * 0.68, height * 0.62);
    if (reduce) return;

    let raf = 0;
    let userMoved = false;
    const t0 = performance.now();
    // Drift on a slow loop until the visitor takes over.
    const drift = (now) => {
      if (userMoved) return;
      const t = (now - t0) / 1000;
      ({ width, height } = rect());
      set(width * (0.5 + 0.28 * Math.sin(t * 0.45)), height * (0.55 + 0.2 * Math.sin(t * 0.7 + 1)));
      raf = requestAnimationFrame(drift);
    };
    raf = requestAnimationFrame(drift);

    const move = (e) => {
      userMoved = true;
      cancelAnimationFrame(raf);
      const r = rect();
      set(e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener("pointermove", move);
    return () => {
      cancelAnimationFrame(raf);
      el.removeEventListener("pointermove", move);
    };
  }, [reduce]);

  const wash = dark ? 52 : 60;
  const lensFilter = dark
    ? "grayscale(1) contrast(1.2) brightness(1.35)"
    : "grayscale(1) contrast(1.25) brightness(1.12)";

  return (
    <div ref={root} className="relative h-[100svh] min-h-[600px] touch-pan-y overflow-hidden">
      {/* the painting, washed so the title stays readable */}
      <div className="absolute inset-0">
        <Strokes pigments={pigments} />
        <div className="absolute inset-0" style={{ background: `color-mix(in oklab, var(--c-bg) ${wash}%, transparent)` }} />
      </div>

      {/* the machine's view, visible only through the lens */}
      <div
        className="absolute inset-0"
        style={{ clipPath: "circle(clamp(90px, 14vw, 170px) at var(--x) var(--y))" }}
        aria-hidden="true"
      >
        <div className="absolute inset-0" style={{ filter: lensFilter }}>
          <Strokes pigments={pigments} />
        </div>
        <div
          className="absolute inset-0"
          style={{
            backgroundImage:
              "linear-gradient(to right, var(--grid-line) 1px, transparent 1px), linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px)",
            backgroundSize: "9px 9px",
          }}
        />
      </div>

      {/* lens rim */}
      <div
        className="pointer-events-none absolute rounded-full border-2 border-accent"
        style={{
          width: "clamp(180px, 28vw, 340px)",
          height: "clamp(180px, 28vw, 340px)",
          left: "var(--x)",
          top: "var(--y)",
          transform: "translate(-50%, -50%)",
          boxShadow:
            "0 0 0 8px color-mix(in oklab, var(--c-accent) 14%, transparent), 0 0 70px color-mix(in oklab, var(--c-accent) 30%, transparent)",
        }}
        aria-hidden="true"
      />

      {/* melt the painting into the page below */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-48 bg-gradient-to-b from-transparent to-bg" aria-hidden="true" />

      <div className="pointer-events-none relative z-10 flex h-full flex-col items-center justify-center px-5 pt-16 text-center">
        {children}
      </div>
    </div>
  );
}
