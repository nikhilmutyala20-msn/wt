/** Presents the landing hero and starts mode selection when the user chooses to analyze video. */

import { ArrowRight } from "lucide-react";
import Logo from "../components/Logo";
import ThemeToggle from "../components/ThemeToggle";
import { useTheme } from "../theme/ThemeContext";

function StartButton({ onStart }) {
  return (
    <button
      type="button"
      onClick={onStart}
      className="landing-start-button inline-flex items-center gap-2 rounded-full bg-amber-400 px-9 py-3.5 text-sm font-extrabold tracking-widest text-slate-900 shadow-lg shadow-amber-400/20 transition hover:bg-amber-300 hover:shadow-amber-300/30"
    >
      START <ArrowRight className="h-4 w-4" />
    </button>
  );
}

export default function LandingPage({ onStart }) {
  const { theme } = useTheme();
  const lightMode = theme === "light";

  return (
    <div className="landing-page relative min-h-screen overflow-hidden bg-black text-slate-50">
      <section className="relative flex min-h-[100svh] flex-col">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
          style={{
            background: lightMode
              ? "radial-gradient(ellipse 75% 50% at 50% 18%, rgba(37,99,235,0.16), transparent 70%), radial-gradient(ellipse 55% 40% at 80% 75%, rgba(219,39,119,0.10), transparent 70%)"
              : "radial-gradient(ellipse 75% 50% at 50% 18%, rgba(59,130,246,0.22), transparent 70%), radial-gradient(ellipse 55% 40% at 80% 75%, rgba(236,72,153,0.16), transparent 70%)",
          }}
        />

        <header className="relative mx-auto flex w-full max-w-6xl items-center justify-between px-5 py-6 sm:px-8">
          <Logo light={!lightMode} />
          <ThemeToggle />
        </header>

        <div className="relative mx-auto flex w-full max-w-4xl flex-1 flex-col items-center justify-center px-5 pb-24 pt-8 text-center sm:px-8">
          <p className="text-xs font-bold uppercase tracking-[0.25em] text-sky-300">
            OCR wicket segmentation · Ball pitching analytics
          </p>
          <h1 className="font-display mt-5 text-5xl leading-[1.04] tracking-tight text-white sm:text-6xl lg:text-7xl">
            Automated Wicket Tracker
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-slate-300">
            WicketTracker finds the exact spot where the ball pitched on every delivery, maps line and length zones across the MCC pitch, and generates coach-ready heatmaps.
          </p>
          <div className="mt-9">
            <StartButton onStart={onStart} />
          </div>
        </div>
      </section>
    </div>
  );
}
