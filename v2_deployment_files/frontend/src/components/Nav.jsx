import { Link, NavLink } from "react-router-dom";
import { useTheme } from "../hooks/Theme.jsx";
import { useModelInfo } from "../hooks/ModelInfo.jsx";
import { MoonIcon, SunIcon } from "./Icons.jsx";

function Status() {
  const { info, failed } = useModelInfo();
  let tone = "bg-soft";
  let label = "Checking…";
  if (failed) [tone, label] = ["bg-bad", "Detector offline"];
  else if (info?.ready) [tone, label] = ["bg-good", "Detector online"];
  else if (info) [tone, label] = ["bg-bad", "Model not loaded"];
  return (
    <p className="flex items-center gap-2 text-[15px]" role="status">
      <span className={`h-2.5 w-2.5 rounded-full ${tone}`} aria-hidden="true" />
      <span className="hidden sm:inline">{label}</span>
      <span className="sr-only sm:hidden">{label}</span>
    </p>
  );
}

export default function Nav() {
  const { theme, toggle } = useTheme();
  const quiet = "text-[15px] text-soft transition-colors hover:text-ink";
  const dark = theme === "dark";
  return (
    <header className="fixed inset-x-0 top-0 z-30 border-b border-line bg-bg/75 backdrop-blur-md">
      <nav aria-label="Main" className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5 sm:px-8">
        <div className="flex items-center gap-5 sm:gap-9">
          <Link to="/" className="text-xl font-extrabold tracking-tight">
            S.C.R.A.M
          </Link>
          <NavLink to="/analyse" className={({ isActive }) => `${quiet} ${isActive ? "!text-ink" : ""}`}>
            Analyse
          </NavLink>
          <Link to="/#model" className={`${quiet} hidden sm:inline`}>
            The model
          </Link>
          <Link to="/#how" className={`${quiet} hidden sm:inline`}>
            How it works
          </Link>
        </div>
        <div className="flex items-center gap-3">
          <Status />
          <button
            type="button"
            onClick={toggle}
            aria-label={dark ? "Switch to the light theme" : "Switch to the dark theme"}
            className="grid h-10 w-10 place-items-center rounded-full transition-colors hover:bg-panel"
          >
            {dark ? <SunIcon className="h-5 w-5" /> : <MoonIcon className="h-5 w-5" />}
          </button>
        </div>
      </nav>
    </header>
  );
}
