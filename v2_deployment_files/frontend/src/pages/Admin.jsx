import { useEffect, useState } from "react";
import { admin } from "../services/api.js";
import Dashboard from "./admin/Dashboard.jsx";

const field =
  "mt-2 w-full rounded-2xl border border-line bg-panel px-4 py-3 text-base outline-none transition-colors focus:border-accent";

function Login({ onLoggedIn }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const { username: name } = await admin.login(username.trim(), password);
      onLoggedIn(name);
    } catch (err) {
      setError(err.message);
      setPassword("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-md px-5 pb-24 pt-36 sm:px-8">
      <h1 className="text-5xl font-extrabold leading-[0.98] tracking-[-0.035em]">Admin sign in</h1>
      <p className="mt-4 text-soft">This area is for the site administrator. Visitors can analyse images without signing in.</p>
      <form onSubmit={submit} className="mt-10 space-y-5">
        <label className="block text-[15px] font-medium">
          Username
          <input className={field} value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus required />
        </label>
        <label className="block text-[15px] font-medium">
          Password
          <input className={field} type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
        </label>
        {error && (
          <p role="alert" className="border-l-2 border-bad pl-4 text-[15px]">
            {error}
          </p>
        )}
        <button
          type="submit" disabled={busy || !username || !password}
          className="rounded-full bg-accent px-8 py-3.5 font-semibold text-on-accent transition-transform hover:scale-[1.03] disabled:opacity-50 disabled:hover:scale-100"
        >
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </div>
  );
}

export default function Admin() {
  const [state, setState] = useState({ status: "checking", user: null });

  // Keep this area out of search engines.
  useEffect(() => {
    const meta = document.createElement("meta");
    meta.name = "robots";
    meta.content = "noindex";
    document.head.appendChild(meta);
    return () => meta.remove();
  }, []);

  useEffect(() => {
    admin.me().then((u) => setState({ status: "in", user: u.username })).catch(() => setState({ status: "out", user: null }));
  }, []);

  if (state.status === "checking") return <p className="px-5 pt-40 text-center text-soft">Checking your session…</p>;
  if (state.status === "out") return <Login onLoggedIn={(user) => setState({ status: "in", user })} />;
  return <Dashboard user={state.user} onLoggedOut={() => setState({ status: "out", user: null })} />;
}
