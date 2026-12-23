import { useCallback, useEffect, useRef, useState } from "react";
import { admin } from "../../services/api.js";
import { ChartCard, ColumnChart, EmptyChart, Legend, LineChart, Meter, ShareBar, DataTable } from "./charts.jsx";
import History from "./History.jsx";
import { fmtBytes, fmtDateTime, fmtDay, fmtDuration, fmtMs, fmtNum, fmtPct, fmtTime } from "./format.js";

const HUMAN = "var(--viz-human)";
const AI = "var(--viz-ai)";
const OPS = "var(--viz-ops)";
const OPS2 = "var(--viz-ops2)";
const CRITICAL = "#dc3c3d";
const btn = "rounded-full border border-line px-4 py-2 text-sm font-medium transition-colors hover:bg-raised";

const shortDate = (iso) => new Date(iso).toLocaleDateString([], { month: "short", day: "numeric" });

function Heading({ children, note }) {
  return (
    <div className="mt-16 mb-5">
      <h2 className="text-3xl font-extrabold leading-tight tracking-tight">{children}</h2>
      {note && <p className="mt-1 text-soft">{note}</p>}
    </div>
  );
}

function Tile({ label, value, hint }) {
  return (
    <div className="bg-raised p-5">
      <dt className="text-sm text-soft">{label}</dt>
      <dd className="mt-1 break-words text-2xl font-extrabold leading-tight tracking-tight sm:text-3xl">{value}</dd>
      {hint && <p className="mt-0.5 text-sm text-soft">{hint}</p>}
    </div>
  );
}

function Fact({ label, children }) {
  return (
    <div className="flex justify-between gap-4 border-t border-line py-2.5 text-[15px]">
      <dt className="text-soft">{label}</dt>
      <dd className="text-right font-medium">{children}</dd>
    </div>
  );
}

export default function Dashboard({ user, onLoggedOut }) {
  const [data, setData] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [updated, setUpdated] = useState(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const loggedOut = useRef(onLoggedOut);
  loggedOut.current = onLoggedOut;

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [overview, predictions, performance, system] = await Promise.all([
        admin.overview(), admin.predictions(), admin.performance(), admin.system(),
      ]);
      setData({ overview, predictions, performance, system });
      setUpdated(new Date());
      setError(null);
    } catch (e) {
      if (e.status === 401) loggedOut.current();
      else setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, 30000);
    return () => clearInterval(id);
  }, [load]);

  const refresh = () => {
    load();
    setRefreshKey((k) => k + 1);
  };
  const logOut = () => admin.logout().catch(() => {}).finally(onLoggedOut);

  const { overview: ov, predictions: pr, performance: pf, system: sy } = data;

  return (
    <div className="mx-auto max-w-6xl px-5 pb-24 pt-28 sm:px-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-5xl font-extrabold leading-[0.98] tracking-[-0.035em] sm:text-6xl">Dashboard</h1>
          <p className="mt-3 text-soft">
            Signed in as {user}.{updated && ` Updated ${fmtTime(updated)}, refreshes every 30 seconds.`}
          </p>
        </div>
        <div className="flex gap-3">
          <button type="button" onClick={refresh} disabled={loading} className={btn}>{loading ? "Refreshing…" : "Refresh"}</button>
          <button type="button" onClick={logOut} className={btn}>Log out</button>
        </div>
      </div>

      {error && <p role="alert" className="mt-6 border-l-2 border-bad pl-4 text-[15px]">{error}</p>}
      {!ov ? (
        !error && <p className="mt-16 text-soft">Loading the dashboard…</p>
      ) : (
        <>
          {/* ------------------------------------------------------------ overview */}
          <section aria-label="Overview" className="mt-12 grid gap-6 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
            <div className="min-w-0 rounded-[28px] border border-line bg-raised p-7 sm:p-9">
              <p className="text-soft">Images analysed</p>
              <p className="mt-2 text-7xl font-extrabold leading-none tracking-tight sm:text-8xl">{fmtNum(ov.total)}</p>
              <div className="mt-9">
                <ShareBar
                  ariaLabel={`${ov.real} human-made and ${ov.ai} AI-generated`}
                  parts={[{ name: "Human-made", value: ov.real, color: HUMAN }, { name: "AI-generated", value: ov.ai, color: AI }]}
                />
                <div className="mt-3 flex flex-wrap justify-between gap-x-6 gap-y-1">
                  <Legend items={[{ name: `Human-made, ${fmtNum(ov.real)}`, color: HUMAN }, { name: `AI-generated, ${fmtNum(ov.ai)}`, color: AI }]} />
                </div>
              </div>
            </div>
            <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-[28px] border border-line bg-line">
              <Tile label="Last 24 hours" value={fmtNum(ov.last_24h)} hint="images analysed" />
              <Tile label="Average confidence" value={fmtPct(ov.avg_confidence)} hint="in the side it chose" />
              <Tile label="Average analysis time" value={fmtMs(ov.avg_inference_ms)} hint="per image" />
              <Tile label="Stored images" value={fmtNum(ov.stored_images)} hint={fmtBytes(ov.stored_bytes)} />
              <Tile label="Database" value={ov.database === "postgresql" ? "PostgreSQL" : ov.database === "sqlite" ? "SQLite" : ov.database} hint={ov.database === "sqlite" ? "Switch to PostgreSQL for real use" : "Connected"} />
              <Tile label="App running for" value={fmtDuration(ov.uptime_s)} hint="since the last restart" />
            </dl>
          </section>

          {/* ------------------------------------------------------------ activity */}
          <Heading note="How people are using the detector, and how the model behaves.">Activity</Heading>
          <div className="grid gap-6">
            <ChartCard
              title="Analyses per day"
              subtitle="The last 30 days, by your local calendar day."
              loading={loading}
              legend={<Legend items={[{ name: "Human-made", color: HUMAN }, { name: "AI-generated", color: AI }]} />}
              table={{
                columns: ["Day", "Human-made", "AI-generated", "Total"],
                rows: [...pr.daily].reverse().map((d) => [fmtDay(d.date), d.real, d.ai, d.real + d.ai]),
              }}
            >
              <ColumnChart
                ariaLabel="Stacked columns of analyses per day for the last 30 days. Use the table view for the numbers."
                items={pr.daily.map((d) => ({
                  label: fmtDay(d.date), xLabel: fmtDay(d.date),
                  segments: [{ name: "Human-made", value: d.real, color: HUMAN }, { name: "AI-generated", value: d.ai, color: AI }],
                }))}
              />
            </ChartCard>

            <div className="grid gap-6 lg:grid-cols-2">
              <ChartCard
                title="How sure the model is"
                subtitle="Chance of AI for each analysis. Left of 50% leaned human-made, right leaned AI."
                loading={loading}
                legend={<Legend items={[{ name: "Leaned human-made", color: HUMAN }, { name: "Leaned AI", color: AI }]} />}
                table={{
                  columns: ["Chance of AI", "Analyses"],
                  rows: pr.ai_probability_histogram.map((b) => [`${b.from}% to ${b.to}%`, b.count]),
                }}
              >
                {pr.ai_probability_histogram.every((b) => b.count === 0) ? (
                  <EmptyChart height={220}>No analyses yet.</EmptyChart>
                ) : (
                  <ColumnChart
                    height={220}
                    ariaLabel="Columns showing how many analyses fell in each chance-of-AI range. Use the table view for the numbers."
                    items={pr.ai_probability_histogram.map((b) => ({
                      label: `${b.from}% to ${b.to}% chance of AI`, xLabel: `${b.from}%`,
                      segments: [{ name: "analyses", value: b.count, color: b.from < 50 ? HUMAN : AI }],
                    }))}
                  />
                )}
              </ChartCard>

              <ChartCard
                title="Analysis time"
                subtitle={`The latest ${fmtNum(pf.inference.series.length)} analyses. Median ${fmtMs(pf.inference.p50_ms)}, slowest ${fmtMs(pf.inference.max_ms)}.`}
                loading={loading}
                table={{
                  columns: ["When", "Time"],
                  rows: [...pf.inference.series].reverse().map((s) => [fmtDateTime(s.t), fmtMs(s.ms)]),
                }}
              >
                <LineChart
                  height={220} area
                  ariaLabel="Line of analysis time for the latest analyses. Use the table view for the numbers."
                  series={[{ name: "Analysis time", color: OPS, fmt: fmtMs }]}
                  fmtY={(v) => fmtMs(v)}
                  refLine={pf.inference.p95_ms != null ? { value: pf.inference.p95_ms, label: `Slowest 5%: ${fmtMs(pf.inference.p95_ms)}` } : undefined}
                  points={pf.inference.series.map((s) => ({ label: fmtDateTime(s.t), xTick: shortDate(s.t), values: [s.ms] }))}
                />
              </ChartCard>
            </div>
          </div>

          {/* ------------------------------------------------------------ server */}
          <Heading note="The machine this runs on, and how the API is holding up.">Server</Heading>
          <div className="grid gap-6">
            <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
              <section className="min-w-0 rounded-[28px] border border-line bg-raised p-6 sm:p-7">
                <h3 className="text-xl font-bold tracking-tight">Right now</h3>
                <div className="mt-5 space-y-6">
                  <Meter label="Processor" percent={sy.current.cpu_percent} detail={`${sy.current.cpu_cores} cores`} />
                  <Meter label="Memory" percent={sy.current.ram_percent} detail={`${sy.current.ram_used_gb.toFixed(1)} of ${sy.current.ram_total_gb.toFixed(1)} GB in use`} />
                  <Meter label="Disk" percent={sy.current.disk_percent} detail={`${sy.current.disk_used_gb.toFixed(0)} of ${sy.current.disk_total_gb.toFixed(0)} GB used`} />
                </div>
                <dl className="mt-7">
                  <Fact label="Graphics card">{sy.gpu.available ? sy.gpu.name : "None in use, the model runs on the CPU"}</Fact>
                  <Fact label="This app's memory">{Math.round(sy.current.api_process_mb).toLocaleString()} MB</Fact>
                  <Fact label="Computer running for">{fmtDuration(sy.server_uptime_s)}</Fact>
                </dl>
              </section>

              <ChartCard
                title="Processor and memory"
                subtitle="The last 24 hours, one reading a minute."
                loading={loading}
                legend={<Legend items={[{ name: "Processor", color: OPS }, { name: "Memory", color: OPS2 }]} />}
                table={{
                  columns: ["Time", "Processor", "Memory"],
                  rows: [...sy.series].reverse().map((s) => [fmtDateTime(s.t), `${s.cpu.toFixed(0)}%`, `${s.ram.toFixed(0)}%`]),
                }}
              >
                <LineChart
                  height={250} yMax={100}
                  ariaLabel="Lines of processor and memory use over the last 24 hours. Use the table view for the numbers."
                  series={[{ name: "Processor", color: OPS, fmt: (v) => `${v.toFixed(0)}%` }, { name: "Memory", color: OPS2, fmt: (v) => `${v.toFixed(0)}%` }]}
                  fmtY={(v) => `${Math.round(v)}%`}
                  points={sy.series.map((s) => ({ label: fmtDateTime(s.t), xTick: fmtTime(s.t), values: [s.cpu, s.ram] }))}
                />
              </ChartCard>
            </div>

            <ChartCard
              title="API requests"
              subtitle={`The last hour, in five-minute steps. Counted since the server last started, and the dashboard's own requests are left out.`}
              loading={loading}
              legend={<Legend items={[{ name: "Requests", color: OPS }, { name: "Server errors", color: CRITICAL }]} />}
              table={{
                columns: ["Window", "Requests", "Server errors"],
                rows: pf.api.series.map((s, i) => [`${(pf.api.series.length - i) * 5 - 5} to ${(pf.api.series.length - i) * 5} min ago`, s.requests, s.errors]).reverse(),
              }}
            >
              <dl className="mb-6 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-line bg-line sm:grid-cols-4">
                <Tile label="Requests" value={fmtNum(pf.api.requests)} />
                <Tile label="Server errors" value={fmtNum(pf.api.server_errors)} hint={`${(pf.api.error_rate * 100).toFixed(1)}% of requests`} />
                <Tile label="Average time" value={fmtMs(pf.api.avg_ms)} />
                <Tile label="Slowest 5%" value={fmtMs(pf.api.p95_ms)} />
              </dl>
              <ColumnChart
                height={180}
                ariaLabel="Columns of API requests per five minutes over the last hour. Use the table view for the numbers."
                items={pf.api.series.map((s, i) => {
                  const ago = (pf.api.series.length - 1 - i) * 5;
                  return {
                    label: ago === 0 ? "The last 5 minutes" : `${ago} to ${ago + 5} minutes ago`,
                    xLabel: ago === 0 ? "now" : `${ago}m`,
                    segments: [
                      { name: "Requests", value: s.requests - s.errors, color: OPS },
                      { name: "Server errors", value: s.errors, color: CRITICAL },
                    ],
                  };
                })}
              />
              {pf.api.endpoints.length > 0 && (
                <div className="mt-6">
                  <DataTable
                    columns={["Endpoint", "Requests", "Average", "Slowest 5%"]}
                    rows={pf.api.endpoints.map((e) => [e.path, fmtNum(e.count), fmtMs(e.avg_ms), fmtMs(e.p95_ms)])}
                  />
                </div>
              )}
            </ChartCard>
          </div>

          {/* ------------------------------------------------------------ history */}
          <Heading note="Every image analysed on the public site. Visitors never see this.">History</Heading>
          <History refreshKey={refreshKey} onChanged={load} onLoggedOut={onLoggedOut} />
        </>
      )}
    </div>
  );
}
