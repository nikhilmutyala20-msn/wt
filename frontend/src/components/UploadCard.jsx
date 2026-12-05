/** Renders the file picker, selected uploads, and run action used by the analyser. */

import { AlertCircle, Activity, Upload, Video, X } from "lucide-react";

// Text and colour shown next to each file in the list
const STATUS = {
  uploading: { text: "Uploading...", color: "text-slate-400" },
  done: { text: "Uploaded", color: "text-sky-400" },
  failed: { text: "Failed", color: "text-red-400" },
};

// Card with the file picker, the list of chosen files, the error message and the Run button
// uploads = [{ key, file, status: "uploading" | "done" | "failed" }]
export default function UploadCard({
  mode,
  uploads,
  errorMessage,
  running,
  analyzing,
  progress,
  progressStage,
  onFilesChosen,
  onRemove,
  onRun,
  onNewSession,
}) {
  const uploading = uploads.some((u) => u.status === "uploading");
  const readyCount = uploads.filter((u) => u.status === "done").length;

  // Text shown inside the file picker
  let pickerText = mode.chooseText;
  if (uploading) pickerText = "Uploading video...";
  else if (uploads.length > 0 && mode.allowMultiple) pickerText = "Add more clips";
  else if (uploads.length > 0) pickerText = "Choose another video";

  return (
    <section className="card p-6">
      <h3 className="mb-4 flex items-center gap-2 text-sm font-bold text-white">
        <Upload className="h-4 w-4 text-sky-400" />
        {mode.uploadTitle}
      </h3>
      <button
        type="button"
        onClick={onNewSession}
        disabled={running || uploading}
        className="mb-3 text-xs font-semibold text-slate-400 hover:text-sky-300 disabled:cursor-not-allowed disabled:opacity-50"
      >
        Start new upload session
      </button>

      <label className={`inset-box flex flex-col items-center justify-center p-5 text-center transition ${running ? "cursor-not-allowed opacity-50" : "cursor-pointer hover:opacity-90"}`}>
        <Video className="mb-2 h-6 w-6 text-slate-400" />
        <span className="text-xs font-semibold text-slate-200">{pickerText}</span>
        <input
          type="file"
          accept="video/*"
          multiple={mode.allowMultiple}
          disabled={running}
          className="hidden"
          onChange={(e) => {
            onFilesChosen(Array.from(e.target.files));
            e.target.value = ""; // lets the user choose the same file again
          }}
        />
      </label>

      {/* Chosen files */}
      {uploads.length > 0 && (
        <ul className="mt-3 space-y-1.5">
          {uploads.map((u) => (
            <li key={u.key} className="inset-box flex items-center gap-2 px-3 py-2 text-xs">
              <span className="min-w-0 flex-1 truncate font-semibold text-slate-200">{u.file.name}</span>
              <span className={`shrink-0 font-semibold ${STATUS[u.status].color}`}>{STATUS[u.status].text}</span>
              <button
                type="button"
                onClick={() => onRemove(u.key)}
                disabled={running}
                aria-label={`Remove ${u.file.name}`}
                className="shrink-0 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </li>
          ))}
        </ul>
      )}

      {errorMessage && (
        <div className="inset-box mt-3 flex items-start gap-2 p-3 text-xs font-medium text-red-400">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span className="min-w-0 break-words">{errorMessage}</span>
        </div>
      )}

      <button
        type="button"
        onClick={onRun}
        disabled={uploading || running || readyCount === 0}
        aria-label={analyzing ? `Analysis ${Math.round(progress)}% complete` : undefined}
        className="btn-primary relative mt-5 flex w-full items-center justify-center gap-2 overflow-hidden py-3 text-sm font-bold disabled:cursor-not-allowed disabled:opacity-45"
      >
        {analyzing && (
          <span
            role="progressbar"
            aria-label="Analysis progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress)}
            className="absolute inset-y-0 left-0 bg-sky-400/25 transition-[width] duration-500"
            style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
          />
        )}
        <span className="relative z-10 flex items-center gap-2">
          <Activity className="h-4 w-4" />
          {analyzing
            ? `Analyzing · ${Math.round(progress)}%`
            : running
              ? "Starting..."
              : readyCount > 1 ? `Run (${readyCount} clips)` : "Run"}
        </span>
      </button>
      {analyzing && progressStage && (
        <p className="mt-2 text-center text-xs text-slate-400" aria-live="polite">
          {progressStage}
        </p>
      )}
    </section>
  );
}

