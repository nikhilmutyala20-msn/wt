/** Routes between the landing, analysis, history, and informational screens from the app entry point. */

import { useState } from "react";
import Logo from "./components/Logo";
import SideMenu from "./components/SideMenu";
import AnalyserPage from "./pages/AnalyserPage";
import LandingPage from "./pages/LandingPage";
import ModeSelectPage from "./pages/ModeSelectPage";
import HistoryPage from "./pages/HistoryPage";
import InfoPage from "./pages/InfoPage";

export default function App() {
  const [page, setPage] = useState("landing");
  const [mode, setMode] = useState("single_clip");
  const [menuOpen, setMenuOpen] = useState(false);

  function goTo(newPage) {
    setPage(newPage);
    setMenuOpen(false);
    window.scrollTo(0, 0);
  }

  function openAnalyser(newMode) {
    setMode(newMode);
    goTo("workspace");
  }

  if (page === "landing") {
    return <LandingPage onStart={() => goTo("mode")} />;
  }

  return (
    <div className="relative isolate min-h-screen bg-black text-slate-100">
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 -z-10"
        style={{
          background:
            "radial-gradient(ellipse 80% 50% at 50% -10%, rgba(59,130,246,0.16), transparent 70%), radial-gradient(ellipse 60% 40% at 85% 90%, rgba(236,72,153,0.12), transparent 70%)",
        }}
      />

      <header className="sticky top-0 z-30 border-b border-white/10 bg-black/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3">
          <button
            type="button"
            onClick={() => setMenuOpen(true)}
            aria-label="Open menu"
            aria-expanded={menuOpen}
            className="rounded-xl p-1"
          >
            <Logo />
          </button>
          <button
            type="button"
            onClick={() => goTo("howto")}
            className="text-sm font-semibold text-slate-200 hover:text-pink-300"
          >
            How to use
          </button>
        </div>
      </header>

      <SideMenu
        open={menuOpen}
        page={page}
        mode={mode}
        onClose={() => setMenuOpen(false)}
        onGo={goTo}
        onOpenAnalyser={openAnalyser}
      />

      <div hidden={page !== "workspace"}>
        <AnalyserPage mode={mode} onChangeMode={() => goTo("mode")} />
      </div>

      {page !== "workspace" && (
        <main className="mx-auto max-w-4xl px-4 py-8 sm:py-12">
          {page === "mode" && <ModeSelectPage onPick={openAnalyser} />}
          {page === "history" && <HistoryPage />}
          {page === "workflow" && (
            <InfoPage
              title="Workflow"
              description="WicketTracker processes a delivery in the following stages:"
              items={[
                "Upload validation and isolated session storage",
                "Universal scoreboard OCR (T20, ODI, Test) or direct individual-clip input",
                "Verified wicket clip localization with DRS and replay filtering",
                "Pitch and ball detection with camera-cut rejection",
                "Perspective homography, internal ball tracking, and bounce pitching-point estimation",
                "Line/length classification, aggregate heatmaps, and automatic source-video cleanup",
              ]}
            />
          )}
          {page === "howto" && (
            <InfoPage
              title="How to use"
              description="Choose a mode, upload supported video files, and run the analysis."
              items={[
                "Full Match: upload one complete broadcast recording (MP4, AVI, MOV, MKV, WEBM).",
                "Clips: upload one or more individual delivery videos.",
                "Wait for processing to reach 100% — uploaded videos are automatically deleted afterward to save disk space.",
                "Preview the generated pitch maps inline or open the full interactive HTML Coach Report.",
                "Manage or clear saved reports anytime from Analytics History.",
              ]}
            />
          )}
          {page === "about" && (
            <InfoPage
              title="About WicketTracker"
              description="WicketTracker is a cricket broadcast OCR and ball-pitching analytics application."
              items={[
                "Uses YOLO pitch and ball detector weights with MCC 20.12m x 3.05m planar homography.",
                "Supports T20, ODI, and Test scorebugs across top/bottom and light/dark layouts.",
                "Automatically removes uploaded source videos once analysis completes to prevent storage bloat.",
                "Runs locally on CPU/GPU or via Docker and free Google Colab notebooks.",
              ]}
            />
          )}
        </main>
      )}
    </div>
  );
}
