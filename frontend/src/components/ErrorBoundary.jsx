/** Catches unexpected rendering errors in the React UI and provides a clean recovery action. */

import React from "react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || "An unexpected interface error occurred.",
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <main className="flex min-h-screen items-center justify-center bg-black px-4 text-center text-slate-100">
          <div className="max-w-md rounded-2xl border border-white/10 bg-white/5 p-6 shadow-lg">
            <h1 className="text-xl font-bold text-white">Something went wrong</h1>
            <p className="mt-2 text-sm text-slate-300">{this.state.message}</p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-5 rounded-full bg-amber-400 px-6 py-2.5 text-xs font-bold uppercase tracking-wider text-slate-900 hover:bg-amber-300"
            >
              Reload WicketTracker
            </button>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}
