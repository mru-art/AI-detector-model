import { useCallback, useEffect, useRef, useState } from "react";
import { admin } from "../../services/api.js";
import { fmtBytes, fmtDateTime } from "./format.js";
import { XIcon } from "../../components/Icons.jsx";

const PAGE = 20;
const FILTERS = [["", "All"], ["AI", "AI-generated"], ["REAL", "Human-made"]];
const btn = "rounded-full border border-line px-3.5 py-1.5 text-sm font-medium transition-colors hover:bg-bg";

const verdict = (item) =>
  item.predicted_class === "AI"
    ? { word: "AI-generated", color: "var(--viz-ai)", pct: item.ai_probability }
    : { word: "Human-made", color: "var(--viz-human)", pct: item.real_probability };

function Thumb({ item, onOpen }) {
  const [failed, setFailed] = useState(false);
  if (!item.has_image || failed) {
    return (
      <span className="grid h-14 w-14 place-items-center rounded-xl border border-dashed border-line text-center text-[11px] leading-tight text-soft">
        {item.status === "image_expired" ? "Expired" : "No image"}
      </span>
    );
  }
  return (
    <button type="button" onClick={() => onOpen(item)} aria-label="View the image larger" className="block overflow-hidden rounded-xl">
      <img src={admin.imageUrl(item.id)} alt="" loading="lazy" onError={() => setFailed(true)} className="h-14 w-14 object-cover" />
    </button>
  );
}

function Preview({ item, onClose }) {
  const close = useRef(null);
  useEffect(() => {
    close.current?.focus();
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const v = verdict(item);
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-black/75 p-4" onClick={onClose}>
      <div
        role="dialog" aria-modal="true" aria-label="Analysed image"
        className="max-h-[92vh] w-full max-w-3xl overflow-auto rounded-[28px] border border-line bg-raised p-5 sm:p-7"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <p className="flex items-center gap-2 font-semibold">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: v.color }} aria-hidden="true" />
            {v.word}, {Math.round(v.pct * 100)}%
          </p>
          <button ref={close} type="button" onClick={onClose} className={`${btn} inline-flex items-center gap-1.5`}>
            <XIcon className="h-4 w-4" /> Close
          </button>
        </div>
        <img src={admin.imageUrl(item.id)} alt="The analysed image" className="mx-auto mt-5 max-h-[60vh] rounded-xl object-contain" />
        <dl className="mt-5 grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
          <div><dt className="text-soft">Analysed</dt><dd>{fmtDateTime(item.created_at)}</dd></div>
          <div><dt className="text-soft">Image</dt><dd>{item.image.width} × {item.image.height} px, {item.image.format}, {fmtBytes(item.image.size_bytes)}</dd></div>
          <div><dt className="text-soft">Chance it is AI</dt><dd>{(item.ai_probability * 100).toFixed(1)}%</dd></div>
          <div><dt className="text-soft">Analysis time</dt><dd>{(item.inference_ms / 1000).toFixed(1)} s</dd></div>
          <div className="sm:col-span-2"><dt className="text-soft">Prediction ID</dt><dd className="break-all">{item.id}</dd></div>
        </dl>
      </div>
    </div>
  );
}

export default function History({ refreshKey, onChanged, onLoggedOut }) {
  const [filter, setFilter] = useState("");
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [confirming, setConfirming] = useState(null);
  const [preview, setPreview] = useState(null);

  const fail = useCallback((e) => (e.status === 401 ? onLoggedOut() : setError(e.message)), [onLoggedOut]);

  const load = useCallback(
    async (offset = 0) => {
      setLoading(true);
      try {
        const r = await admin.history({ limit: PAGE, offset, ...(filter ? { predicted_class: filter } : {}) });
        setItems((prev) => (offset ? [...prev, ...r.items] : r.items));
        setTotal(r.total);
        setError(null);
      } catch (e) {
        fail(e);
      } finally {
        setLoading(false);
      }
    },
    [filter, fail]
  );

  useEffect(() => {
    load(0);
  }, [load, refreshKey]);

  const remove = async (id) => {
    try {
      await admin.remove(id);
      setItems((p) => p.filter((i) => i.id !== id));
      setTotal((t) => t - 1);
      setConfirming(null);
      onChanged();
    } catch (e) {
      fail(e);
    }
  };

  return (
    <section className="min-w-0 rounded-[28px] border border-line bg-raised p-6 sm:p-7">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h3 className="text-xl font-bold tracking-tight">Recent analyses</h3>
          <p className="mt-1 text-sm text-soft">{total.toLocaleString()} {filter ? "matching " : ""}in total, newest first. Deleting removes the record and the stored image.</p>
        </div>
        <div role="group" aria-label="Filter by verdict" className="flex gap-2">
          {FILTERS.map(([value, label]) => (
            <button key={label} type="button" aria-pressed={filter === value} onClick={() => setFilter(value)}
              className={`${btn} ${filter === value ? "!border-accent bg-accent/15" : ""}`}>
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && <p role="alert" className="mt-4 border-l-2 border-bad pl-4 text-[15px]">{error}</p>}

      <div className={`mt-5 overflow-x-auto transition-opacity ${loading ? "opacity-60" : ""}`}>
        {items.length === 0 && !loading ? (
          <p className="rounded-xl border border-dashed border-line p-8 text-center text-soft">
            {filter ? "Nothing matches this filter." : "No images have been analysed yet. They will appear here."}
          </p>
        ) : (
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="text-soft">
              <tr>
                <th className="py-2 pr-3 font-medium">Image</th>
                <th className="px-3 py-2 font-medium">Verdict</th>
                <th className="px-3 py-2 font-medium">Analysed</th>
                <th className="px-3 py-2 font-medium">Size</th>
                <th className="py-2 pl-3 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody>
              {items.map((it) => {
                const v = verdict(it);
                return (
                  <tr key={it.id} className="border-t border-line">
                    <td className="py-3 pr-3"><Thumb item={it} onOpen={setPreview} /></td>
                    <td className="px-3 py-3">
                      <p className="flex items-center gap-2 font-semibold">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ background: v.color }} aria-hidden="true" />
                        {v.word}
                      </p>
                      <p className="mt-0.5 text-soft">{Math.round(it.ai_probability * 100)}% chance of AI</p>
                    </td>
                    <td className="px-3 py-3">{fmtDateTime(it.created_at)}</td>
                    <td className="px-3 py-3">
                      {it.image.width} × {it.image.height}
                      <p className="mt-0.5 text-soft">{fmtBytes(it.image.size_bytes)}</p>
                    </td>
                    <td className="py-3 pl-3 text-right">
                      {confirming === it.id ? (
                        <span className="inline-flex gap-2">
                          <button type="button" onClick={() => remove(it.id)} className={`${btn} !border-bad`}>Delete it</button>
                          <button type="button" onClick={() => setConfirming(null)} className={btn}>Keep</button>
                        </span>
                      ) : (
                        <button type="button" onClick={() => setConfirming(it.id)} className={btn}>Delete</button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {items.length < total && (
        <div className="mt-5 text-center">
          <button type="button" onClick={() => load(items.length)} disabled={loading} className={btn}>
            {loading ? "Loading…" : `Show ${Math.min(PAGE, total - items.length)} more`}
          </button>
        </div>
      )}
      {preview && <Preview item={preview} onClose={() => setPreview(null)} />}
    </section>
  );
}
