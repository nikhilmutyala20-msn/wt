/** Renders the WicketTracker mark used by the app shell and landing page. */

// WicketTracker logo: a green square with three stumps and a ball.
// Use light={true} on dark backgrounds.
export default function Logo({ light = false }) {
  return (
    <span className="flex items-center gap-2">
      <svg viewBox="0 0 40 40" className="h-9 w-9 shrink-0" aria-hidden="true">
        <rect width="40" height="40" rx="10" fill="#2563eb" />
        <path d="M14 10v20M20 10v20M26 10v20" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
        <circle cx="29" cy="29" r="5" fill="#ec4899" stroke="#fff" strokeWidth="2" />
      </svg>
      <span className={`font-display text-lg font-bold ${light ? "text-white" : "text-slate-800"}`}>
        Wicket<span className={light ? "text-pink-400" : "text-pink-400"}>Tracker</span>
      </span>
    </span>
  );
}

