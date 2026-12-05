/** Provides the accessible light/dark theme switch used by the app shell and page headers. */

import { Moon, Sun } from "lucide-react";
import { useTheme } from "../theme/ThemeContext";

export default function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();
  const isLight = theme === "light";
  const Icon = isLight ? Sun : Moon;

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={`Switch to ${isLight ? "dark" : "light"} mode`}
      aria-pressed={isLight}
      title={`Switch to ${isLight ? "dark" : "light"} mode`}
      className="theme-toggle btn flex h-10 w-10 items-center justify-center"
    >
      <Icon aria-hidden="true" className="h-4 w-4" />
    </button>
  );
}

