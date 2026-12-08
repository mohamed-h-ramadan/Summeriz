import { BarChart3, CheckCircle2, Info } from "lucide-react";
import type { ModelInfoResponse } from "../types/api";

interface ModelInfoSectionProps {
  modelInfo: ModelInfoResponse | null;
}

const FALLBACK_TEST_ROWS = [
  { lang: "English", samples: 300, r1: 34.02, r2: 12.45, rl: 26.95, rep: "0.0%", novel: "16.7%" },
  { lang: "MSA Arabic", samples: 300, r1: 27.27, r2: 11.73, rl: 23.54, rep: "0.0%", novel: "24.1%" },
  { lang: "Egyptian Arabic", samples: 370, r1: 35.11, r2: 15.46, rl: 31.28, rep: "0.0%", novel: "20.8%" },
];

export function ModelInfoSection({ modelInfo }: ModelInfoSectionProps) {
  const maxInput = modelInfo?.max_input_tokens ?? 512;
  const maxSummary = modelInfo?.max_summary_tokens ?? 96;
  const maxChunked = modelInfo?.max_chunked_input_tokens ?? 2048;

  const evalRows = modelInfo?.evaluation_summary?.test_results
    ? [
        { lang: "English", ...modelInfo.evaluation_summary.test_results.english },
        { lang: "MSA Arabic", ...modelInfo.evaluation_summary.test_results.msa },
        { lang: "Egyptian Arabic", ...modelInfo.evaluation_summary.test_results.egyptian },
      ].map((r) => ({
        lang: r.lang,
        samples: r.samples,
        r1: r.rouge1,
        r2: r.rouge2,
        rl: r.rougeL,
        rep: `${r.repetition_3gram_pct.toFixed(1)}%`,
        novel: `${r.novel_words_pct.toFixed(1)}%`,
      }))
    : FALLBACK_TEST_ROWS;

  return (
    <section id="model-info" className="border-t border-slate-200/80 bg-white py-14 dark:border-slate-800/80 dark:bg-slate-900/40">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="mb-8 flex items-center gap-2.5">
          <BarChart3 className="h-6 w-6 text-blue-600 dark:text-blue-400" />
          <div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
              Winning Model & Verified L4 Evaluation
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              All metrics below are from the independent unseen test split (970 samples, zero leakage).
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Model Specs Card */}
          <div className="rounded-2xl border border-slate-200 bg-slate-50 p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="text-sm font-bold uppercase tracking-wider text-blue-600 dark:text-blue-400">
              Model Specifications
            </h3>
            <dl className="mt-4 space-y-3 text-sm">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Checkpoint</dt>
                <dd className="text-right font-semibold text-slate-900 dark:text-white">exp2_l4_scaled_22k</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Architecture</dt>
                <dd className="text-right font-semibold text-slate-900 dark:text-white">mBART-large-50 (610.9M)</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Max Input Tokens</dt>
                <dd className="font-semibold text-slate-900 dark:text-white">{maxInput} (chunked: {maxChunked})</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Max Summary Tokens</dt>
                <dd className="font-semibold text-slate-900 dark:text-white">{maxSummary}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Decoding</dt>
                <dd className="font-semibold text-slate-900 dark:text-white">Beam=4 · RepPen=1.15</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500 dark:text-slate-400">Training GPU</dt>
                <dd className="font-semibold text-slate-900 dark:text-white">NVIDIA L4 (BF16)</dd>
              </div>
            </dl>
          </div>

          {/* Evaluation Table */}
          <div className="rounded-2xl border border-slate-200 bg-slate-50 p-5 lg:col-span-2 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="text-sm font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
              Independent Test Set Performance
            </h3>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-700 dark:text-slate-400">
                    <th className="pb-2.5 pr-4">Language</th>
                    <th className="pb-2.5 pr-4">Samples</th>
                    <th className="pb-2.5 pr-4">ROUGE-1</th>
                    <th className="pb-2.5 pr-4">ROUGE-2</th>
                    <th className="pb-2.5 pr-4">ROUGE-L</th>
                    <th className="pb-2.5 pr-4">3-Gram Rep</th>
                    <th className="pb-2.5">Novel Words</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800">
                  {evalRows.map((row) => (
                    <tr key={row.lang} className="text-slate-800 dark:text-slate-200">
                      <td className="py-3 pr-4 font-semibold">{row.lang}</td>
                      <td className="py-3 pr-4">{row.samples}</td>
                      <td className="py-3 pr-4 font-medium">{row.r1}</td>
                      <td className="py-3 pr-4 font-medium">{row.r2}</td>
                      <td className="py-3 pr-4 font-bold text-blue-600 dark:text-blue-400">{row.rl}</td>
                      <td className="py-3 pr-4 text-emerald-600 dark:text-emerald-400">{row.rep}</td>
                      <td className="py-3">{row.novel}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-start gap-2 rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600 dark:text-blue-400" />
              <span>
                Trained on leakage-free splits (360 near-duplicates removed across XL-Sum; Group-Aware split on 738 Egyptian topics).
                Input limit (512 tokens) and summary generation limit (96 tokens) are enforced separately.
              </span>
            </div>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap gap-3 text-xs text-slate-600 dark:text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> Zero data leakage verified
          </span>
          <span className="inline-flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> Conservative Arabic cleaning (hamza & dialect preserved)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> 0.0% 3-gram repetition across all 970 test summaries
          </span>
        </div>
      </div>
    </section>
  );
}
