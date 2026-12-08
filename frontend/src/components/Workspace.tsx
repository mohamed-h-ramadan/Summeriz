import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  FileText,
  Loader2,
  Sparkles,
  Trash2,
} from "lucide-react";
import { estimateTokensLocally, summarizeText, tokenizeText } from "../lib/api";
import type { LanguageOption, ModelInfoResponse, SummarizeResponse } from "../types/api";

interface WorkspaceProps {
  modelInfo: ModelInfoResponse | null;
}

const SAMPLE_TEXTS: Record<"english" | "msa" | "egyptian", string> = {
  english:
    "Renewable energy adoption across Europe accelerated sharply over the past five years as governments responded to rising electricity prices, energy security concerns, and legally binding climate targets. Wind and solar installations together generated more electricity than coal and natural gas combined for the first time in several member states. Grid operators warned that rapid expansion of intermittent generation has exposed bottlenecks in transmission infrastructure and battery storage capacity, prompting the European Commission to launch a multi-billion-euro grid modernization plan.",
  msa:
    "أعلنت وزارة النقل والمواصلات اليوم عن إطلاق مرحلة جديدة من مشروع تطوير شبكة السكك الحديدية الكهربائية التي تربط بين المدن الصناعية الكبرى والموانئ البحرية، بهدف خفض تكاليف الشحن وتقليل الاعتماد على النقل البري الثقيل. وأوضح المسؤولون أن المشروع يمتد لمسافة تتجاوز أربعمائة كيلومتر ويشمل تحديث أنظمة الإشارات الإلكترونية وبناء محطات تبادلية حديثة تتيح نقل البضائع والحاويات بسرعة وأمان أعلى، مما يساهم في جذب استثمارات صناعية جديدة.",
  egyptian:
    "الناس دلوقتي في مصر بقت تعتمد على الشغل أونلاين والفريلانس بشكل كبير أوي مقارنة بزمان، خصوصًا الشباب اللي لسه متخرجين من الجامعة ومش لاقيين فرص مناسبة بمرتب كويس في السوق المحلي. الميزة الكبيرة في الشغل ده إنك تقدر تشتغل مع شركات برا مصر من بيتك وتقبض بالعملة الصعبة وتوفر وقت المواصلات والزحمة، بس المنافسة عالمية وشرسة ومحتاجة تخطيط مالي صح وصبر عشان تقدر تبني سمعة قوية وتضمن شغل مستمر.",
};

export function Workspace({ modelInfo }: WorkspaceProps) {
  const [text, setText] = useState("");
  const [language, setLanguage] = useState<LanguageOption>("auto");
  const [useChunking, setUseChunking] = useState(false);
  const [tokenCount, setTokenCount] = useState(0);
  const [tokenSource, setTokenSource] = useState<string>("estimate");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummarizeResponse | null>(null);
  const [copied, setCopied] = useState(false);

  const maxInputTokens = modelInfo?.max_input_tokens ?? 512;
  const maxSummaryTokens = modelInfo?.max_summary_tokens ?? 96;
  const maxChunkedTokens = modelInfo?.max_chunked_input_tokens ?? 2048;

  const isRtl = useMemo(() => {
    if (language === "msa" || language === "egyptian") return true;
    if (language === "english") return false;
    const arCount = (text.match(/[\u0600-\u06FF]/g) || []).length;
    const enCount = (text.match(/[A-Za-z]/g) || []).length;
    return arCount > enCount;
  }, [language, text]);

  // Debounced exact token counting via backend tokenizer (with honest local fallback)
  useEffect(() => {
    if (!text.trim()) {
      setTokenCount(0);
      setTokenSource("exact");
      return;
    }

    setTokenCount(estimateTokensLocally(text, language));
    setTokenSource("estimate");

    const timer = window.setTimeout(async () => {
      try {
        const res = await tokenizeText(text, language);
        setTokenCount(res.token_count);
        setTokenSource(res.tokenizer_source);
      } catch {
        // Keep local fertility estimate if backend is unreachable
      }
    }, 280);

    return () => window.clearTimeout(timer);
  }, [text, language]);

  const exceedsSingle = tokenCount > maxInputTokens;
  const exceedsChunked = tokenCount > maxChunkedTokens;
  const isBlockedByLength = exceedsChunked || (exceedsSingle && !useChunking);

  async function handleSummarize() {
    setError(null);
    if (!text.trim()) {
      setError("Please enter or paste text before summarizing.");
      return;
    }
    if (isBlockedByLength) {
      setError(
        exceedsChunked
          ? `Input (${tokenCount} tokens) exceeds the maximum chunked limit (${maxChunkedTokens} tokens). Please shorten the text.`
          : `Input (${tokenCount} tokens) exceeds the single-pass limit (${maxInputTokens} tokens). Shorten your text or enable Long-Text Chunking below.`
      );
      return;
    }

    setLoading(true);
    try {
      const data = await summarizeText({
        text,
        language,
        num_beams: 4,
        max_summary_tokens: maxSummaryTokens,
        use_chunking: useChunking,
      });
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "An unexpected error occurred while summarizing.");
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    setText("");
    setResult(null);
    setError(null);
    setCopied(false);
  }

  async function handleCopy() {
    if (!result?.summary) return;
    try {
      await navigator.clipboard.writeText(result.summary);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Clipboard copy failed. Please copy the summary manually.");
    }
  }

  return (
    <section id="workspace" className="mx-auto max-w-6xl px-4 py-12 sm:px-6">
      <div className="mb-6 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Summarization Workspace
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Select a language or let Summeriz auto-detect English, MSA Arabic, or Egyptian Arabic.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Try sample:</span>
          {(["english", "msa", "egyptian"] as const).map((langKey) => (
            <button
              key={langKey}
              type="button"
              onClick={() => {
                setLanguage(langKey);
                setText(SAMPLE_TEXTS[langKey]);
                setError(null);
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-blue-500"
            >
              {langKey === "english" ? "English" : langKey === "msa" ? "MSA العربية" : "Egyptian مصري"}
            </button>
          ))}
        </div>
      </div>

      {/* Main Side-by-Side Desktop / Stacked Mobile Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Input Card */}
        <div className="flex flex-col rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="source-text" className="text-sm font-semibold text-slate-800 dark:text-slate-200">
              Source Document
            </label>

            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
              {(
                [
                  { id: "auto", label: "Auto" },
                  { id: "english", label: "English" },
                  { id: "msa", label: "MSA" },
                  { id: "egyptian", label: "Egyptian" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setLanguage(opt.id)}
                  className={`rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                    language === opt.id
                      ? "bg-white text-blue-600 shadow-sm dark:bg-slate-950 dark:text-blue-400"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <textarea
            id="source-text"
            dir={isRtl ? "rtl" : "ltr"}
            rows={11}
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              if (error) setError(null);
            }}
            placeholder={
              isRtl
                ? "اكتب أو الصق النص العربي الفصيح أو المصري هنا لتلخيصه..."
                : "Paste or type your English, MSA Arabic, or Egyptian Arabic document here..."
            }
            className="bidi-plaintext w-full flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed text-slate-900 outline-none transition focus:border-blue-500 focus:bg-white focus:ring-2 focus:ring-blue-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus:border-blue-500"
          />

          {/* Live Token Counter & Explicit Limit Validation */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              <span
                data-testid="token-counter"
                className={`font-semibold ${
                  isBlockedByLength
                    ? "text-red-600 dark:text-red-400"
                    : exceedsSingle
                      ? "text-amber-600 dark:text-amber-400"
                      : "text-slate-600 dark:text-slate-300"
                }`}
              >
                {tokenCount} / {useChunking ? maxChunkedTokens : maxInputTokens} tokens
              </span>
              <span className="text-slate-400">
                ({tokenSource === "winning_checkpoint_tokenizer" ? "exact tokenizer" : "estimated"})
              </span>
            </div>

            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-600 dark:text-slate-400">
              <input
                type="checkbox"
                checked={useChunking}
                onChange={(e) => setUseChunking(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
              />
              Long-text chunking (up to {maxChunkedTokens} tok)
            </label>
          </div>

          {isBlockedByLength && (
            <p className="mt-2 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950/40 dark:text-red-300">
              Input exceeds the {useChunking ? `${maxChunkedTokens}-token chunked` : `${maxInputTokens}-token single-pass`} limit.
              Summeriz never silently truncates text.
            </p>
          )}

          <div className="mt-4 flex items-center justify-end gap-2.5">
            <button
              type="button"
              onClick={handleClear}
              disabled={!text && !result}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-4 py-2.5 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Trash2 className="h-4 w-4" />
              Clear
            </button>
            <button
              type="button"
              onClick={handleSummarize}
              disabled={loading || !text.trim() || isBlockedByLength}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {loading ? "Summarizing..." : "Summarize"}
            </button>
          </div>
        </div>

        {/* Output Card */}
        <div className="flex flex-col rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-sm font-semibold text-slate-800 dark:text-slate-200">
              Generated Summary
            </span>

            <button
              type="button"
              onClick={handleCopy}
              disabled={!result?.summary}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? "Copied" : "Copy"}
            </button>
          </div>

          <div className="flex flex-1 flex-col justify-between rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950">
            {loading ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-3 py-12 text-slate-500 dark:text-slate-400">
                <Loader2 className="h-7 w-7 animate-spin text-blue-600" />
                <p className="text-sm font-medium">Running mBART-large-50 beam search decoding...</p>
              </div>
            ) : error ? (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
              >
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
                <span>{error}</span>
              </div>
            ) : result ? (
              <div className="space-y-4">
                <p
                  dir={result.language === "english" ? "ltr" : "rtl"}
                  className="bidi-plaintext text-base leading-relaxed text-slate-900 dark:text-slate-100"
                >
                  {result.summary}
                </p>
                {result.warning && (
                  <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
                    {result.warning}
                  </p>
                )}
              </div>
            ) : (
              <div className="flex flex-1 flex-col items-center justify-center gap-2 py-12 text-center text-slate-400 dark:text-slate-500">
                <FileText className="h-9 w-9 opacity-60" />
                <p className="text-sm font-medium">Your abstractive summary will appear here.</p>
                <p className="max-w-xs text-xs">
                  Max single-pass input: {maxInputTokens} tokens · Max generated summary: {maxSummaryTokens} tokens.
                </p>
              </div>
            )}

            {/* Summary Metrics Strip */}
            <div className="mt-6 grid grid-cols-3 gap-2 border-t border-slate-200 pt-4 text-center dark:border-slate-800">
              <div className="rounded-lg bg-white p-2.5 dark:bg-slate-900">
                <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Input Tokens</div>
                <div className="mt-0.5 text-sm font-bold text-slate-900 dark:text-white">
                  {result ? result.input_tokens : "—"}
                </div>
              </div>
              <div className="rounded-lg bg-white p-2.5 dark:bg-slate-900">
                <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Summary Tokens</div>
                <div className="mt-0.5 text-sm font-bold text-slate-900 dark:text-white">
                  {result ? result.summary_tokens : "—"}
                </div>
              </div>
              <div className="rounded-lg bg-white p-2.5 dark:bg-slate-900">
                <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Compression</div>
                <div className="mt-0.5 text-sm font-bold text-emerald-600 dark:text-emerald-400">
                  {result ? `${result.compression_ratio}%` : "—"}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
