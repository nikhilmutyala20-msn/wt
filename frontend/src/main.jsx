/** Bootstraps the React app and installs the global theme provider for the root HTML page. */

import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import NotFound from "./pages/NotFound";
import { ThemeProvider } from "./theme/ThemeContext";
import "./index.css";

// Only the home page exists. Any other address shows the 404 page.
const path = window.location.pathname.replace(/\/+$/, "") || "/";
const isHome = path === "/" || path === "/index.html";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ThemeProvider>{isHome ? <App /> : <NotFound />}</ThemeProvider>
  </React.StrictMode>
);

