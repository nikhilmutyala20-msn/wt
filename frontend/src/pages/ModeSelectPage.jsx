/** Lets users choose an analysis mode before the app shell opens the workspace. */

import { ArrowRight, Clock } from "lucide-react";
import { MODES } from "../modes";

// Page where the user picks Full Match or Clips
export default function ModePage({ onPick }) {
  return (
    <div className="text-center">
      <h1 className="text-3xl font-extrabold text-white sm:text-4xl">Select Analysis Mode</h1>
      <p className="mx-auto mt-2 max-w-lg text-slate-300">
        Choose whether to process a complete broadcast recording or individual delivery clips.
      </p>

      <div className="mt-8 grid gap-5 sm:grid-cols-2">
        {MODES.map((mode) => {
          const Icon = mode.icon;
          const hoverStyle = mode.comingSoon
            ? "cursor-not-allowed opacity-70"
            : "hover:-translate-y-0.5 hover:border-pink-400 hover:shadow-lg hover:shadow-pink-500/10";

          return (
            <button
              key={mode.key}
              type="button"
              disabled={mode.comingSoon}
              onClick={() => onPick(mode.key)}
              className={`group rounded-2xl border border-white/10 bg-white/5 p-6 text-left shadow-sm transition ${hoverStyle}`}
            >
              <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-blue-500/15 text-sky-300">
                <Icon className="h-6 w-6" />
              </span>
              <span className="mt-4 block text-xl font-bold text-white">{mode.cardTitle}</span>
              <span className="mt-2 block text-sm leading-relaxed text-slate-300">{mode.cardText}</span>

              {mode.comingSoon ? (
                <span className="mt-4 inline-flex items-center gap-1.5 rounded-full bg-amber-400/15 px-3 py-1 text-xs font-bold text-amber-300">
                  <Clock className="h-3.5 w-3.5" />
                  Coming soon
                </span>
              ) : (
                <span className="mt-4 inline-flex items-center gap-1 text-sm font-bold text-sky-300">
                  Choose <ArrowRight className="h-4 w-4 transition group-hover:translate-x-1" />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

