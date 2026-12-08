import { useState } from "react";
import { Menu, Moon, Sparkles, Sun, X } from "lucide-react";

interface HeaderProps {
  theme: "light" | "dark";
  onToggleTheme: () => void;
  backendStatus: "online" | "degraded" | "offline";
}

export function Header({ theme, onToggleTheme, backendStatus }: HeaderProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const statusBadge =
    backendStatus === "online"
      ? { label: "Model Ready", cls: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30" }
      : backendStatus === "degraded"
        ? { label: "API Online (Weights Pending)", cls: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30" }
        : { label: "Backend Offline", cls: "bg-slate-500/15 text-slate-600 dark:text-slate-400 border-slate-500/30" };

  return (
    <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-950/85">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
        <a href="#" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-sm">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <span className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">Summeriz</span>
            <span className="ml-1.5 rounded-md bg-blue-600/10 px-1.5 py-0.5 text-xs font-semibold text-blue-700 dark:text-blue-300">
              2.0
            </span>
          </div>
        </a>

        <nav className="hidden items-center gap-6 text-sm font-medium text-slate-600 dark:text-slate-300 md:flex">
          <a href="#workspace" className="transition hover:text-blue-600 dark:hover:text-blue-400">
            Workspace
          </a>
          <a href="#model-info" className="transition hover:text-blue-600 dark:hover:text-blue-400">
            Model & Metrics
          </a>
          <a href="#about" className="transition hover:text-blue-600 dark:hover:text-blue-400">
            Architecture
          </a>
        </nav>

        <div className="flex items-center gap-2.5">
          <span
            className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium sm:inline-flex ${statusBadge.cls}`}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-current" />
            {statusBadge.label}
          </span>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 transition hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label="Toggle navigation menu"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 md:hidden dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="border-t border-slate-200 bg-white px-4 py-3 md:hidden dark:border-slate-800 dark:bg-slate-950">
          <div className="flex flex-col gap-2 text-sm font-medium">
            <a href="#workspace" onClick={() => setMobileOpen(false)} className="rounded-lg px-3 py-2 hover:bg-slate-100 dark:hover:bg-slate-900">
              Workspace
            </a>
            <a href="#model-info" onClick={() => setMobileOpen(false)} className="rounded-lg px-3 py-2 hover:bg-slate-100 dark:hover:bg-slate-900">
              Model & Metrics
            </a>
            <a href="#about" onClick={() => setMobileOpen(false)} className="rounded-lg px-3 py-2 hover:bg-slate-100 dark:hover:bg-slate-900">
              Architecture
            </a>
          </div>
        </div>
      )}
    </header>
  );
}
