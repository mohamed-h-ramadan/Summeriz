import { Github } from "lucide-react";

export function Footer() {
  return (
    <footer className="border-t border-slate-200 bg-white py-8 dark:border-slate-800 dark:bg-slate-950">
      <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-4 text-xs text-slate-500 sm:flex-row sm:px-6 dark:text-slate-400">
        <div>
          <span className="font-semibold text-slate-800 dark:text-slate-200">Summeriz 2.0</span> · Multilingual
          Abstractive Text Summarization (English · MSA · Egyptian Arabic)
        </div>
        <div className="flex items-center gap-4">
          <a
            href="https://github.com/mohamed-h-ramadan/Summeriz"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 transition hover:text-blue-600 dark:hover:text-blue-400"
          >
            <Github className="h-4 w-4" />
            GitHub Repository
          </a>
        </div>
      </div>
    </footer>
  );
}
