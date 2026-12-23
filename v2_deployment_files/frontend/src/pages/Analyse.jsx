import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { predictImage } from "../services/api.js";
import { useModelInfo } from "../hooks/ModelInfo.jsx";
import { CheckIcon, CopyIcon, ImagePlusIcon, SwapIcon, XIcon } from "../components/Icons.jsx";

const TYPES = ["image/jpeg", "image/png", "image/webp"];

function checkFile(file, maxMb) {
  if (!TYPES.includes(file.type)) return "That file type isn't supported. Choose a JPEG, PNG or WebP image.";
  if (file.size > maxMb * 1024 * 1024) return `That file is larger than ${maxMb} MB. Choose a smaller image or export it at lower quality.`;
  if (file.size === 0) return "That file is empty.";
  return null;
}

function fmtPct(p) {
  const v = p * 100;
  if (v > 0 && v < 1) return "<1";
  if (v > 99 && v < 100) return ">99";
  return String(Math.round(v));
}

const chip =
  "inline-flex items-center gap-1.5 rounded-full border border-line bg-bg/80 px-3.5 py-2 text-sm font-medium backdrop-blur transition-colors hover:bg-bg";

function Stat({ label, children }) {
  return (
    <div className="border-b border-line px-7 py-4 sm:px-9 [&:nth-child(odd)]:border-r">
      <dt className="text-sm text-soft">{label}</dt>
      <dd className="mt-0.5 font-semibold">{children}</dd>
    </div>
  );
}

function ResultPanel({ result }) {
  const reduce = useReducedMotion();
  const [copied, setCopied] = useState(false);
  const ai = result.prediction === "AI";
  const pct = result.ai_probability * 100;
  const tone = ai ? "bg-bad" : "bg-good";

  const copyId = async () => {
    try {
      await navigator.clipboard.writeText(result.id);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      /* clipboard blocked: the ID is still visible to select */
    }
  };

  return (
    <section aria-labelledby="verdict" className="overflow-hidden rounded-[28px] border border-line bg-raised">
      <div className="px-7 pb-8 pt-8 sm:px-9 sm:pt-9">
        <p className="inline-flex items-center gap-2 rounded-full border border-line px-3.5 py-1.5 text-sm font-medium">
          <span className={`h-2.5 w-2.5 rounded-full ${tone}`} aria-hidden="true" />
          {ai ? "AI-generated" : "Human-made"}
        </p>
        <h2 id="verdict" className="mt-5 text-balance text-4xl font-extrabold leading-[1.02] tracking-tight sm:text-5xl">
          {ai ? "Likely made by a model" : "Likely made by hand"}
        </h2>
        {result.generator && <p className="mt-3 text-lg text-soft">Closest match: {result.generator}</p>}

        <div className="mt-8 flex items-end gap-4">
          <span className="text-7xl font-extrabold leading-none tracking-tight [font-variant-numeric:tabular-nums] sm:text-8xl">
            {fmtPct(result.ai_probability)}
            <span className="ml-1 text-4xl text-soft sm:text-5xl">%</span>
          </span>
          <span className="pb-1.5 text-[15px] leading-tight text-soft">
            chance it was
            <br />
            made by AI
          </span>
        </div>

        {/* The scale runs from human-made (left) to AI-generated (right); the tick marks 50%. */}
        <div className="mt-8" role="img" aria-label={`Probability the image is AI-generated: ${fmtPct(result.ai_probability)} percent`}>
          <div className="scale-bar relative h-2.5 rounded-full">
            <div className="absolute -bottom-1 -top-1 left-1/2 w-px bg-ink/40" />
            <motion.div
              className="absolute top-1/2 h-6 w-6 rounded-full border-[3px] border-raised bg-ink shadow-md"
              style={{ x: "-50%", y: "-50%" }}
              initial={{ left: reduce ? `${pct}%` : "50%" }}
              animate={{ left: `${pct}%` }}
              transition={{ type: "spring", stiffness: 70, damping: 16 }}
            />
          </div>
          <div className="mt-3 flex justify-between text-sm text-soft">
            <span>Human-made</span>
            <span>AI-generated</span>
          </div>
        </div>
      </div>

      {result.notes.length > 0 && (
        <div className="border-t border-line px-7 py-5 sm:px-9">
          <ul className="space-y-2 border-l-2 border-accent pl-4 text-[15px]">
            {result.notes.map((n) => <li key={n}>{n}</li>)}
          </ul>
        </div>
      )}

      <div className="flex items-center gap-4 border-t border-line px-7 py-5 sm:px-9">
        <div className="flex gap-1.5" aria-hidden="true">
          {Array.from({ length: result.crops.total }, (_, i) => (
            <span key={i} className={`h-3.5 w-3.5 rounded-[5px] ${i < result.crops.agree ? tone : "border border-soft"}`} />
          ))}
        </div>
        <p className="text-[15px]">
          {result.crops.agree} of {result.crops.total} crops agree
        </p>
      </div>

      <dl className="grid grid-cols-2 border-t border-line">
        <Stat label="Confidence">{Math.round(result.confidence * 100)}% in its choice</Stat>
        <Stat label="Analysis time">{(result.inference_ms / 1000).toFixed(1)} s</Stat>
        <Stat label="Image">
          {result.image.width} × {result.image.height} px, {result.image.format}
        </Stat>
        <Stat label="Analysed">
          {new Date(result.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}
        </Stat>
      </dl>

      <div className="flex items-center justify-between gap-4 px-7 py-4 sm:px-9">
        <div className="min-w-0">
          <p className="text-sm text-soft">Prediction ID</p>
          <p className="break-all text-sm">{result.id}</p>
        </div>
        <button type="button" onClick={copyId} className={`${chip} shrink-0`}>
          {copied ? <CheckIcon className="h-4 w-4" /> : <CopyIcon className="h-4 w-4" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>

      {result.sources.length > 2 && (
        <details className="border-t border-line px-7 py-4 sm:px-9">
          <summary className="cursor-pointer text-[15px] font-medium">Probability by source</summary>
          <ul className="mt-3 space-y-1 text-[15px]">
            {result.sources.map((s) => (
              <li key={s.id} className="flex justify-between gap-4">
                <span>{s.label}</span>
                <span>{(s.probability * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ul>
        </details>
      )}

      <p className="border-t border-line px-7 py-5 text-sm text-soft sm:px-9">
        This is the model's best guess, not proof of who or what made the image.
      </p>
    </section>
  );
}

function Waiting({ phase }) {
  return (
    <div className="rounded-[28px] border border-line bg-raised p-8 sm:p-9" role="status">
      <p className="flex items-center gap-2 text-sm font-medium">
        <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-accent" aria-hidden="true" />
        {phase === "uploading" ? "Uploading" : "Reading the image"}
      </p>
      <h2 className="mt-5 text-3xl font-extrabold leading-tight tracking-tight sm:text-4xl">
        The model is taking a close look
      </h2>
      <p className="prose-copy mt-4 text-soft">
        The image is shrunk and re-saved the way the training images were, then five crops are checked at full detail.
        On a CPU this can take a few seconds.
      </p>
    </div>
  );
}

function Idle() {
  return (
    <div className="rounded-[28px] border border-dashed border-line p-8 sm:p-9">
      <h2 className="text-2xl font-bold tracking-tight">Your result will appear here</h2>
      <p className="prose-copy mt-3 text-soft">
        You'll see a verdict, how far the model leans toward AI, and a note whenever it is unsure.
      </p>
    </div>
  );
}

export default function Analyse() {
  const { info } = useModelInfo();
  const maxMb = info?.limits?.max_upload_mb ?? 15;
  const inputRef = useRef(null);
  const job = useRef(null);

  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [phase, setPhase] = useState("idle"); // idle | ready | uploading | analysing | done
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [over, setOver] = useState(false);

  const busy = phase === "uploading" || phase === "analysing";

  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  const choose = useCallback(
    (f) => {
      if (!f) return;
      job.current?.abort();
      const problem = checkFile(f, maxMb);
      if (problem) {
        setError(problem);
        return;
      }
      setError(null);
      setResult(null);
      setFile(f);
      setPreviewUrl(URL.createObjectURL(f));
      setPhase("ready");
    },
    [maxMb]
  );

  // Paste an image from the clipboard anywhere on the page.
  useEffect(() => {
    const onPaste = (e) => {
      if (busy) return;
      const f = [...(e.clipboardData?.files ?? [])][0];
      if (f) {
        e.preventDefault();
        choose(f);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [choose, busy]);

  const clear = () => {
    job.current?.abort();
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    setProgress(0);
    setPhase("idle");
    if (inputRef.current) inputRef.current.value = "";
  };

  const run = async () => {
    setError(null);
    setProgress(0);
    setPhase("uploading");
    job.current = predictImage(file, (p) => {
      setProgress(p);
      if (p >= 1) setPhase("analysing");
    });
    try {
      const data = await job.current.promise;
      setResult(data);
      setPhase("done");
    } catch (e) {
      if (e.cancelled) return;
      setError(e.message);
      setPhase("ready");
    }
  };

  const openPicker = () => inputRef.current?.click();

  let stageStyle = "border-dashed border-line bg-panel";
  if (previewUrl) stageStyle = "border-line bg-panel";
  else if (over) stageStyle = "border-dashed border-accent bg-accent/10";

  let right;
  if (result && !busy) right = <ResultPanel key={result.id} result={result} />;
  else if (busy) right = <Waiting key="busy" phase={phase} />;
  else right = <Idle key="idle" />;

  return (
    <div className="mx-auto max-w-6xl px-5 pb-24 pt-28 sm:px-8">
      <h1 className="text-5xl font-extrabold leading-[0.98] tracking-[-0.035em] sm:text-6xl">Analyse an artwork</h1>
      <p className="prose-copy mt-5 text-lg text-soft">
        Add a picture and the model will say whether it looks human-made or AI-generated.
      </p>

      <div className="mt-12 grid items-start gap-10 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] lg:gap-14">
        <div className="lg:sticky lg:top-24">
          <div
            onDragOver={(e) => { e.preventDefault(); if (!busy) setOver(true); }}
            onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOver(false); }}
            onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy) choose(e.dataTransfer.files?.[0]); }}
            className={`relative aspect-[4/3] overflow-hidden rounded-[28px] border-2 transition-colors ${stageStyle}`}
          >
            {previewUrl ? (
              <>
                <img src={previewUrl} alt="" aria-hidden="true" className="absolute inset-0 h-full w-full scale-110 object-cover opacity-40 blur-2xl" />
                <img src={previewUrl} alt="The image you chose" className="absolute inset-0 h-full w-full object-contain p-5 drop-shadow-[0_12px_32px_rgba(0,0,0,0.35)] sm:p-7" />
                {busy && (
                  <div className="scan-grid absolute inset-0" aria-hidden="true">
                    <div className="scan-line" />
                  </div>
                )}
                <div className="absolute right-3 top-3 flex gap-2 sm:right-4 sm:top-4">
                  {busy ? (
                    <button type="button" onClick={clear} className={chip}>
                      <XIcon className="h-4 w-4" /> Cancel
                    </button>
                  ) : (
                    <>
                      <button type="button" onClick={openPicker} className={chip}>
                        <SwapIcon className="h-4 w-4" /> Replace
                      </button>
                      <button type="button" onClick={clear} className={chip}>
                        <XIcon className="h-4 w-4" /> Remove
                      </button>
                    </>
                  )}
                </div>
              </>
            ) : (
              <div className="absolute inset-0 flex flex-col items-center justify-center px-5 text-center">
                <span className="grid h-[72px] w-[72px] place-items-center rounded-full bg-bg">
                  <ImagePlusIcon className="h-8 w-8" />
                </span>
                <p className="mt-6 text-2xl font-extrabold tracking-tight sm:text-3xl">Drop an artwork here</p>
                <p className="mt-2 text-lg text-soft">
                  or{" "}
                  <button type="button" onClick={openPicker} className="font-medium text-accent underline underline-offset-4">
                    choose a file
                  </button>
                  , or paste one
                </p>
                <p className="mt-4 text-sm text-soft">JPEG, PNG or WebP, up to {maxMb} MB</p>
              </div>
            )}
          </div>

          <input
            ref={inputRef}
            type="file"
            accept={TYPES.join(",")}
            className="sr-only"
            tabIndex={-1}
            aria-label="Choose an image file"
            onChange={(e) => choose(e.target.files?.[0])}
          />

          {error && (
            <p role="alert" className="mt-4 border-l-2 border-bad pl-4 text-[15px]">
              {error}
            </p>
          )}

          {file && (
            <div className="mt-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <p className="min-w-0 truncate text-[15px] text-soft">
                  {file.name}, {(file.size / 1024 / 1024).toFixed(2)} MB
                </p>
                {(phase === "ready" || busy) && (
                  <button
                    type="button"
                    onClick={run}
                    disabled={busy}
                    className="rounded-full bg-accent px-8 py-3.5 font-semibold text-on-accent transition-transform hover:scale-[1.03] disabled:opacity-50 disabled:hover:scale-100"
                  >
                    {busy ? "Analysing…" : "Analyse artwork"}
                  </button>
                )}
              </div>
              {busy && (
                <div className="mt-4">
                  <div className="h-1.5 overflow-hidden rounded-full bg-panel">
                    <div
                      className="h-full rounded-full bg-accent transition-[width]"
                      style={{ width: `${phase === "analysing" ? 100 : progress * 100}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div aria-live="polite">
          <AnimatePresence mode="wait">
            <motion.div
              key={result && !busy ? result.id : busy ? "busy" : "idle"}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
            >
              {right}
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
