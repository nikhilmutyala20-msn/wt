/** Coordinates video selection, uploads, analysis requests, inline heatmap previews, and cleanup feedback. */

import { useEffect, useRef, useState } from "react";
import { ExternalLink, FileText, Target, CheckCircle2 } from "lucide-react";
import { createUploadSession, startAnalysis, uploadVideo } from "../api";
import { getMode } from "../modes";
import Toast from "../components/Toast";
import UploadCard from "../components/UploadCard";

const EMPTY_BY_MODE = {
  full_match: [],
  single_clip: [],
};

const ARTIFACT_LABELS = {
  "pitch_kde_heatmap_12_wickets.png": "Pitch KDE Heatmap",
  "output_2_topdown_pitch_length_map.png": "Top-Down Pitch Length Map",
  "output_3_broadcast_and_length_zone_pitch_map.png": "Broadcast & Length Zone Map",
  "line_length_matrix_heatmap.png": "Line x Length Matrix",
  "coach_wicket_zone_heatmap_report.html": "Coach HTML Report",
};

export default function AnalyserPage({ mode: modeKey, onChangeMode }) {
  const mode = getMode(modeKey);

  const [uploadsByMode, setUploadsByMode] = useState(EMPTY_BY_MODE);
  const [analysisByMode, setAnalysisByMode] = useState({});
  const [isAnalyzingByMode, setIsAnalyzingByMode] = useState({});
  const [progressByMode, setProgressByMode] = useState({});
  const [progressStageByMode, setProgressStageByMode] = useState({});
  const [isStartingSessionByMode, setIsStartingSessionByMode] = useState({});
  const [errorsByMode, setErrorsByMode] = useState({});
  const uploads = uploadsByMode[modeKey] || [];
  const nextKey = useRef(0);
  const sessionIds = useRef({});
  const sessionPromises = useRef({});

  const [toast, setToast] = useState(null);
  const analysis = analysisByMode[modeKey] || null;
  const isAnalyzing = Boolean(isAnalyzingByMode[modeKey]);
  const progress = progressByMode[modeKey] || 0;
  const progressStage = progressStageByMode[modeKey] || "";
  const isStartingSession = Boolean(isStartingSessionByMode[modeKey]);
  const errorMessage = errorsByMode[modeKey] || "";

  useEffect(() => {
    setErrorsByMode((current) => ({ ...current, [modeKey]: "" }));
    setToast(null);
  }, [modeKey]);

  function showToast(type, text) {
    setToast({ type, text, id: Date.now() });
  }

  function showError(text, forMode = modeKey) {
    setErrorsByMode((current) => ({ ...current, [forMode]: text }));
    showToast("error", text);
  }

  async function getSessionId(forMode) {
    if (sessionIds.current[forMode]) return sessionIds.current[forMode];
    if (!sessionPromises.current[forMode]) {
      sessionPromises.current[forMode] = createUploadSession(forMode)
        .then(({ session_id }) => {
          sessionIds.current[forMode] = session_id;
          return session_id;
        })
        .finally(() => {
          delete sessionPromises.current[forMode];
        });
    }
    return sessionPromises.current[forMode];
  }

  function updateUpload(forMode, key, changes) {
    setUploadsByMode((current) => ({
      ...current,
      [forMode]: (current[forMode] || []).map((upload) =>
        upload.key === key ? { ...upload, ...changes } : upload
      ),
    }));
  }

  function removeUpload(key) {
    setUploadsByMode((current) => ({
      ...current,
      [modeKey]: (current[modeKey] || []).filter((upload) => upload.key !== key),
    }));
    setAnalysisByMode((current) => ({ ...current, [modeKey]: null }));
  }

  async function handleNewSession() {
    if (isAnalyzing || uploads.some((upload) => upload.status === "uploading")) return;
    setUploadsByMode((current) => ({ ...current, [modeKey]: [] }));
    setAnalysisByMode((current) => ({ ...current, [modeKey]: null }));
    setErrorsByMode((current) => ({ ...current, [modeKey]: "" }));
    delete sessionIds.current[modeKey];
    delete sessionPromises.current[modeKey];
    setIsStartingSessionByMode((current) => ({ ...current, [modeKey]: true }));
    try {
      const { session_id } = await createUploadSession(modeKey);
      sessionIds.current[modeKey] = session_id;
    } catch (error) {
      showError(error.message || "Couldn't start a new upload session.");
    } finally {
      setIsStartingSessionByMode((current) => ({ ...current, [modeKey]: false }));
    }
  }

  async function handleFilesChosen(chosenFiles) {
    setErrorsByMode((current) => ({ ...current, [modeKey]: "" }));
    setAnalysisByMode((current) => ({ ...current, [modeKey]: null }));

    const videos = chosenFiles.filter((f) => !f.type || f.type.startsWith("video/"));
    const skipped = chosenFiles.length - videos.length;
    if (skipped === 1) showError("That file isn't a video. Please choose an MP4 (or other video) file.");
    if (skipped > 1) showError(`${skipped} files aren't videos and were skipped. Please choose MP4 (or other video) files.`);
    if (videos.length === 0) return;

    const newUploads = videos.map((file) => ({ key: nextKey.current++, file, status: "uploading" }));
    setUploadsByMode((current) => ({
      ...current,
      [modeKey]: mode.allowMultiple
        ? [...(current[modeKey] || []), ...newUploads]
        : newUploads,
    }));

    const results = await Promise.all(
      newUploads.map(async (item) => {
        try {
          const sessionId = await getSessionId(modeKey);
          const data = await uploadVideo(item.file, { mode: modeKey, sessionId });
          updateUpload(modeKey, item.key, { status: "done", uploadId: data.upload_id });
          return null;
        } catch (e) {
          updateUpload(modeKey, item.key, { status: "failed" });
          return e.message || "Upload failed. Please try again.";
        }
      })
    );

    const failures = results.filter(Boolean);
    const uploaded = videos.length - failures.length;
    if (failures.length > 0) showError(failures[0], modeKey);
    else showToast("success", uploaded === 1 ? "Video uploaded. Ready to analyze." : `${uploaded} videos uploaded. Ready to analyze.`);
  }

  async function handleRun() {
    setErrorsByMode((current) => ({ ...current, [modeKey]: "" }));
    setProgressByMode((current) => ({ ...current, [modeKey]: 0 }));
    setProgressStageByMode((current) => ({ ...current, [modeKey]: "Preparing analysis" }));
    setIsAnalyzingByMode((current) => ({ ...current, [modeKey]: true }));
    try {
      const readyUploads = uploads.filter((u) => u.status === "done");
      const sessionId = await getSessionId(modeKey);
      const result = await startAnalysis({
        mode: modeKey,
        session_id: sessionId,
        upload_ids: readyUploads.map((u) => u.uploadId),
        onProgress: (value, stage) => {
          setProgressByMode((current) => ({ ...current, [modeKey]: value }));
          setProgressStageByMode((current) => ({ ...current, [modeKey]: stage }));
        },
      });
      setProgressByMode((current) => ({ ...current, [modeKey]: 100 }));
      setAnalysisByMode((current) => ({ ...current, [modeKey]: result }));
      // Backend auto-cleaned source videos for this session; reset session for the next run
      if (result.uploads_cleaned) {
        delete sessionIds.current[modeKey];
        delete sessionPromises.current[modeKey];
        setUploadsByMode((current) => ({ ...current, [modeKey]: [] }));
      }
      const deliveryCount = result.deliveries.length;
      showToast("success", `Analysis complete: ${deliveryCount} ${deliveryCount === 1 ? "delivery" : "deliveries"} processed.`);
    } catch (e) {
      showError(e.message || "Couldn't start the analysis. Please try again.");
    } finally {
      setIsAnalyzingByMode((current) => ({ ...current, [modeKey]: false }));
    }
  }

  const imageArtifacts = analysis
    ? Object.entries(analysis.artifacts || {}).filter(([name]) => name.endsWith(".png"))
    : [];
  const htmlReportUrl = analysis?.artifacts?.["coach_wicket_zone_heatmap_report.html"];

  return (
    <div className="text-slate-100">
      <Toast toast={toast} onClose={() => setToast(null)} />

      <main className="mx-auto max-w-7xl space-y-6 px-3 pb-10 pt-2 sm:px-4">
        <section className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-extrabold text-white">{mode.title}</h1>
            <button type="button" onClick={onChangeMode} className="text-sm font-semibold text-sky-300 hover:underline">
              Change mode
            </button>
          </div>
        </section>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <aside className="lg:col-span-4">
            <UploadCard
              mode={mode}
              uploads={uploads}
              errorMessage={errorMessage}
              running={isAnalyzing || isStartingSession}
              analyzing={isAnalyzing}
              progress={progress}
              progressStage={progressStage}
              onFilesChosen={handleFilesChosen}
              onRemove={removeUpload}
              onRun={handleRun}
              onNewSession={handleNewSession}
              key={modeKey}
            />
          </aside>

          <section className="space-y-6 lg:col-span-8">
            {analysis ? (
              <div className="card space-y-6 p-6" aria-live="polite">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-bold text-white">Analysis results</h2>
                    <p className="mt-1 text-xs text-slate-400">
                      {analysis.deliveries.length} {analysis.deliveries.length === 1 ? "delivery" : "deliveries"} analyzed.
                      {modeKey === "full_match" && analysis.wicket_clips?.length > 0 &&
                        ` ${analysis.wicket_clips.length} wicket clip${analysis.wicket_clips.length === 1 ? "" : "s"} extracted.`}
                      {analysis.skipped?.length > 0 && ` ${analysis.skipped.length} clip${analysis.skipped.length === 1 ? "" : "s"} skipped.`}
                    </p>
                    {analysis.uploads_cleaned && (
                      <p className="mt-1.5 inline-flex items-center gap-1.5 text-xs text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Source videos automatically removed to keep storage clean.
                      </p>
                    )}
                  </div>
                  {htmlReportUrl && (
                    <a
                      href={htmlReportUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs font-bold"
                    >
                      <FileText className="h-4 w-4" />
                      Open Coach HTML Report
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>

                {imageArtifacts.length > 0 && (
                  <div className="grid gap-4 sm:grid-cols-2">
                    {imageArtifacts.map(([name, url]) => (
                      <a
                        key={name}
                        href={url}
                        target="_blank"
                        rel="noreferrer"
                        className="inset-box group overflow-hidden p-3 transition hover:border-sky-400/50"
                      >
                        <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-200">
                          <span>{ARTIFACT_LABELS[name] || name}</span>
                          <ExternalLink className="h-3.5 w-3.5 text-sky-400 opacity-70 group-hover:opacity-100" />
                        </div>
                        <img
                          src={url}
                          alt={ARTIFACT_LABELS[name] || name}
                          loading="lazy"
                          className="w-full rounded-lg border border-white/10 object-contain bg-black/40"
                        />
                      </a>
                    ))}
                  </div>
                )}

                <ul className="grid gap-3 sm:grid-cols-2">
                  {analysis.deliveries.map((delivery, index) => (
                    <li key={`${delivery.clip_name}-${index}`} className="inset-box p-4">
                      <h3 className="truncate text-sm font-bold text-white">{delivery.clip_name}</h3>
                      <p className="mt-2 text-xs font-medium text-sky-300">
                        {delivery.length_zone || "Unknown length"} · {delivery.line_zone || "Unknown line"}
                        {delivery.bowler_type ? ` · ${delivery.bowler_type}` : ""}
                      </p>
                      <p className="mt-1 text-xs text-slate-400">
                        Pitching: {delivery.pitching_distance_m == null
                          ? "N/A (full toss)"
                          : `${delivery.pitching_distance_m.toFixed(2)} m`}
                        {" · "}Offset: {delivery.lateral_offset_m == null
                          ? "N/A"
                          : `${delivery.lateral_offset_m.toFixed(2)} m`}
                      </p>
                      {delivery.matrix_18_cell && (
                        <p className="mt-1 text-xs text-slate-400">
                          Matrix cell: {delivery.matrix_18_cell}
                        </p>
                      )}
                      {delivery.corridor_of_uncertainty && (
                        <p className="mt-2 text-xs text-amber-300">
                          Corridor of uncertainty
                        </p>
                      )}
                    </li>
                  ))}
                </ul>

                {analysis.skipped?.length > 0 && (
                  <p className="text-xs text-amber-300">
                    Not analyzed: {analysis.skipped.map((clip) => `${clip.filename}: ${clip.reason}`).join("; ")}
                  </p>
                )}
              </div>
            ) : (
              <div className="card flex flex-col items-center justify-center p-12 text-center">
                <div className="inset-box mb-4 flex h-16 w-16 items-center justify-center text-sky-400">
                  <Target className="h-8 w-8" />
                </div>
                <h3 className="text-base font-bold text-white">
                  {isAnalyzing
                    ? modeKey === "full_match" ? "Analyzing full match..." : "Analyzing clips..."
                    : mode.emptyTitle}
                </h3>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                  {isAnalyzing
                    ? modeKey === "full_match"
                      ? "Reading the scoreboard, extracting wicket clips, then analyzing each clip. Keep this tab open."
                      : "The ball and pitch models are processing your uploaded clips."
                    : mode.emptyText}
                </p>
              </div>
            )}
          </section>
        </div>
      </main>

      <footer className="mx-auto max-w-7xl px-4 pb-8 text-center text-xs font-medium text-slate-400">
        © {new Date().getFullYear()} WicketTracker. Ball pitching &amp; dismissal-zone analytics.
      </footer>
    </div>
  );
}
