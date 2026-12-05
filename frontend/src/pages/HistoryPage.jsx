/** Displays saved analysis history with storage usage and cleanup controls. */

import { useEffect, useState } from "react";
import { Trash2, HardDrive } from "lucide-react";
import { cleanupStorage, deleteAnalysis, getStorageSummary, listAnalyses } from "../api";

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let value = bytes;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export default function HistoryPage() {
  const [analyses, setAnalyses] = useState([]);
  const [storage, setStorage] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);

  async function refresh() {
    setLoading(true);
    setError("");
    try {
      const [analysesData, storageData] = await Promise.all([
        listAnalyses(),
        getStorageSummary().catch(() => null),
      ]);
      setAnalyses(analysesData.analyses || []);
      setStorage(storageData);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function handleDelete(analysisId) {
    setBusy(true);
    try {
      await deleteAnalysis(analysisId);
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleClearAll() {
    setBusy(true);
    try {
      await cleanupStorage({ clearAnalyses: true });
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-white sm:text-3xl">Analytics History</h1>
          {storage && (
            <p className="mt-1 flex items-center gap-2 text-xs text-slate-400">
              <HardDrive className="h-3.5 w-3.5 text-sky-400" />
              Reports: {formatBytes(storage.analyses_bytes)} · Pending uploads: {formatBytes(storage.uploads_bytes)}
            </p>
          )}
        </div>
        {analyses.length > 0 && (
          <button
            type="button"
            disabled={busy}
            onClick={handleClearAll}
            className="btn inline-flex items-center gap-2 px-3 py-2 text-xs font-semibold text-red-300"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear All History
          </button>
        )}
      </div>

      {loading && <p className="text-slate-400">Loading saved analyses...</p>}
      {error && <p className="text-red-300">{error}</p>}
      {!loading && !error && analyses.length === 0 && (
        <div className="card p-6 text-sm text-slate-400">
          No completed analyses have been saved yet.
        </div>
      )}

      {analyses.length > 0 && (
        <ul className="grid gap-3">
          {analyses.map((analysis) => (
            <li key={analysis.analysis_id} className="inset-box p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="font-bold text-white">
                    {analysis.mode === "full_match" ? "Full Match" : "Individual Clips"}
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    {analysis.delivery_count} {analysis.delivery_count === 1 ? "delivery" : "deliveries"} ·{" "}
                    {analysis.skipped_count} skipped
                    {analysis.created_at
                      ? ` · ${new Date(analysis.created_at * 1000).toLocaleString()}`
                      : ""}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {Object.entries(analysis.artifacts || {}).map(([name, url]) => (
                    <a
                      key={name}
                      href={url}
                      target="_blank"
                      rel="noreferrer"
                      className="btn px-3 py-2 text-xs text-sky-300"
                    >
                      {name}
                    </a>
                  ))}
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => handleDelete(analysis.analysis_id)}
                    aria-label="Delete analysis"
                    className="btn px-2.5 py-2 text-xs text-red-300"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
