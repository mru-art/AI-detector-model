import { Link } from "react-router-dom";
import { useModelInfo } from "../hooks/ModelInfo.jsx";

/** Tell visitors honestly what happens to an upload, based on how the server is configured. */
function privacyLine(privacy) {
  if (!privacy) return "Uploaded images are analysed on this server and are not shared.";
  if (!privacy.stores_uploads) return "Uploaded images are analysed on this server and are not kept.";
  const days = privacy.retention_days ? ` for ${privacy.retention_days} days` : "";
  return `Uploaded images are analysed on this server and kept privately${days}. Only the site administrator can see them, and they are never shared.`;
}

export default function Footer() {
  const { info } = useModelInfo();
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-8 gap-y-3 px-5 py-8 text-sm text-soft sm:px-8">
        <p className="max-w-2xl">{privacyLine(info?.privacy)}</p>
        {/* Deliberately quiet: this is the way in for the administrator, not for visitors. */}
        <Link to="/admin" className="opacity-60 transition-opacity hover:opacity-100">
          Admin
        </Link>
      </div>
    </footer>
  );
}
