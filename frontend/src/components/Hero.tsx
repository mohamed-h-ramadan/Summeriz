import { ArrowDown, Cpu, Globe2, ShieldCheck } from "lucide-react";

export function Hero() {
  return (
    <section className="relative overflow-hidden border-b border-slate-200/70 bg-gradient-to-b from-blue-50/70 via-white to-slate-50 py-14 sm:py-20 dark:border-slate-800/70 dark:from-slate-900 dark:via-slate-950 dark:to-slate-950">
      <div className="mx-auto max-w-5xl px-4 text-center sm:px-6">
        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-blue-200 bg-blue-50 px-3.5 py-1 text-xs font-semibold text-blue-700 dark:border-blue-500/30 dark:bg-blue-500/10 dark:text-blue-300">
          <Cpu className="h-3.5 w-3.5" />
          Fine-Tuned mBART-large-50 Seq2Seq Transformer · Trained on NVIDIA L4
        </div>

        <h1 className="mx-auto max-w-3xl text-3xl font-extrabold tracking-tight text-slate-900 sm:text-5xl dark:text-white">
          Turn Long Text into Clear, Meaningful Summaries.
        </h1>

        <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg dark:text-slate-300">
          Summeriz uses deep learning and sequence-to-sequence models to extract the most important
          information from your documents across <strong>English</strong>,{" "}
          <strong>Modern Standard Arabic (MSA)</strong>, and <strong>Egyptian Arabic</strong>.
        </p>

        <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
          <a
            href="#workspace"
            className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700"
          >
            Start Summarizing
            <ArrowDown className="h-4 w-4" />
          </a>
          <a
            href="#model-info"
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            View L4 Evaluation Results
          </a>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200/80 bg-white/80 px-4 py-3 text-xs font-medium text-slate-700 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-300">
            <Globe2 className="h-4 w-4 text-blue-600 dark:text-blue-400" />
            English · MSA · Egyptian Arabic
          </div>
          <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200/80 bg-white/80 px-4 py-3 text-xs font-medium text-slate-700 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-300">
            <ShieldCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
            0.0% 3-Gram Repetition on Test Set
          </div>
          <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200/80 bg-white/80 px-4 py-3 text-xs font-medium text-slate-700 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-300">
            <Cpu className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            Strict 512 Input / 96 Summary Token Limits
          </div>
        </div>
      </div>
    </section>
  );
}
