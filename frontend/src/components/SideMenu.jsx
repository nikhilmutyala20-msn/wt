/** Renders app navigation and invokes the page or analysis-mode callbacks supplied by the app shell. */

import { useEffect, useState } from "react";
import { BarChart3, ChevronDown, History, Home, Info, Menu, Workflow, X } from "lucide-react";
import { MODES } from "../modes";

// Style for one row of the menu. `active` marks the page we are on.
function rowClass(active) {
  const color = active ? "bg-blue-500/20 text-sky-200" : "text-slate-200 hover:bg-white/10";
  return `flex w-full items-center gap-3 rounded-xl px-4 py-3 text-left text-base font-semibold transition ${color}`;
}

// Menu that slides in from the left.
// page / mode = what is open now. onGo(page) opens a page. onOpenAnalyser(mode) opens an analyser.
export default function SideMenu({ open, page, mode, onClose, onGo, onOpenAnalyser }) {
  const [analyserOpen, setAnalyserOpen] = useState(false);

  // Close with the Escape key
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!open) return null;

  const inAnalyser = page === "mode" || page === "workspace";

  return (
    <div className="fixed inset-0 z-40" onClick={onClose}>
      <div className="absolute inset-0 bg-black/60" />

      <nav aria-label="Main menu" onClick={(e) => e.stopPropagation()} className="relative h-full w-72 max-w-[85%] border-r border-white/10 bg-zinc-950 p-5 shadow-2xl">
        <div className="mb-6 flex items-center justify-between">
          <span className="flex items-center gap-2 text-lg font-extrabold">
            <Menu className="h-5 w-5" /> Menu
          </span>
          <button type="button" onClick={onClose} aria-label="Close menu" className="rounded-lg p-1 hover:bg-white/10">
            <X className="h-5 w-5" />
          </button>
        </div>

        <ul className="space-y-1">
          <li>
            <button
              type="button"
              onClick={() => onGo("landing")}
              className="brand-action mb-2 flex w-full items-center gap-3 rounded-xl bg-gradient-to-r from-blue-500 to-pink-500 px-4 py-3 text-left text-base font-bold text-white shadow-md transition hover:brightness-110"
            >
              <Home className="h-5 w-5" />
              Home
            </button>
          </li>

          <li>
            <button
              type="button"
              onClick={() => setAnalyserOpen(!analyserOpen)}
              aria-expanded={analyserOpen}
              className={`justify-between ${rowClass(inAnalyser)}`}
            >
              <span className="flex items-center gap-3">
                <BarChart3 className="h-5 w-5" />
                Analyser
              </span>
              <ChevronDown className={`h-4 w-4 transition ${analyserOpen ? "rotate-180" : ""}`} />
            </button>

            {analyserOpen && (
              <ul className="ml-4 mt-1 space-y-1 border-l-2 border-blue-500/40 pl-3">
                {MODES.map((m) => (
                  <li key={m.key}>
                    <button
                      type="button"
                      disabled={m.comingSoon}
                      onClick={() => onOpenAnalyser(m.key)}
                      className={`${rowClass(page === "workspace" && mode === m.key)} !py-2 !text-sm ${m.comingSoon ? "cursor-not-allowed opacity-60" : ""}`}
                    >
                      {m.title}
                      {m.comingSoon && (
                        <span className="ml-auto shrink-0 rounded-full bg-amber-400/15 px-2 py-0.5 text-[10px] font-bold text-amber-300">Soon</span>
                      )}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </li>

          <li>
            <button type="button" onClick={() => onGo("history")} className={rowClass(page === "history")}>
              <History className="h-5 w-5" />
              Analytics History
            </button>
          </li>
          <li>
            <button type="button" onClick={() => onGo("workflow")} className={rowClass(page === "workflow")}>
              <Workflow className="h-5 w-5" />
              Workflow
            </button>
          </li>
          <li>
            <button type="button" onClick={() => onGo("about")} className={rowClass(page === "about")}>
              <Info className="h-5 w-5" />
              About Us
            </button>
          </li>
        </ul>
      </nav>
    </div>
  );
}

