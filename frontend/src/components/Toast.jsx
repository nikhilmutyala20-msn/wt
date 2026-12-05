/** Displays a timed success or error notification requested by the analyser. */

import { useEffect } from "react";
import { AlertCircle, CheckCircle2, X } from "lucide-react";

// Small message at the top of the screen. It closes itself after a few seconds.
// toast = { type: "success" | "error", text: "...", id: number }
export default function Toast({ toast, onClose }) {
  useEffect(() => {
    if (!toast) return;
    const seconds = toast.type === "error" ? 6 : 3.5;
    const timer = setTimeout(onClose, seconds * 1000);
    return () => clearTimeout(timer);
  }, [toast]);

  if (!toast) return null;

  const isError = toast.type === "error";
  const Icon = isError ? AlertCircle : CheckCircle2;

  return (
    <div className="pointer-events-none fixed inset-x-0 top-20 z-50 flex justify-center px-4">
      <div
        key={toast.id}
        role={isError ? "alert" : "status"}
        className={`toast-in card pointer-events-auto flex w-full max-w-md items-start gap-2.5 px-4 py-3 text-sm font-medium ${
          isError ? "text-red-300" : "text-sky-300"
        }`}
      >
        <Icon className="mt-0.5 h-4 w-4 shrink-0" />
        <span className="min-w-0 break-words">{toast.text}</span>
        <button type="button" onClick={onClose} aria-label="Dismiss message" className="ml-auto shrink-0 text-slate-400 hover:text-white">
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}

