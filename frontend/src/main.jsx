/** Bootstraps the React app for the root HTML page. */

import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import ErrorBoundary from "./components/ErrorBoundary";
import NotFound from "./pages/NotFound";
import "./index.css";

// Only the home page exists. Any other address shows the 404 page.
const path = window.location.pathname.replace(/\/+$/, "") || "/";
const isHome = path === "/" || path === "/index.html";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ErrorBoundary>{isHome ? <App /> : <NotFound />}</ErrorBoundary>
  </React.StrictMode>
);

