import { Box, Cpu, Database, Layers } from "lucide-react";

const WORKFLOW_STEPS = [
  {
    icon: Database,
    title: "1. Leakage-Free Corpus",
    desc: "XL-Sum (English & MSA) + Omar-youssef Egyptian Arabic cleaned conservatively with 5-gram/TF-IDF near-duplicate removal and Group-Aware topic splitting.",
  },
  {
    icon: Cpu,
    title: "2. mBART-large-50 Seq2Seq",
    desc: "Fine-tuned on Google Colab NVIDIA L4 (BF16) with dialect prefixes ([EN], [MSA], [EGY]), label smoothing, dropout, and decoupled weight decay.",
  },
  {
    icon: Layers,
    title: "3. FastAPI Inference Service",
    desc: "Loads the winning checkpoint once at startup, counts exact tokens, enforces 512/96 limits without silent truncation, and supports optional chunking.",
  },
  {
    icon: Box,
    title: "4. Docker & Modern Frontend",
    desc: "Containerized with Docker Compose and read-only artifact volumes, paired with a responsive React + TypeScript + Tailwind UI served via Nginx.",
  },
];

export function AboutSection() {
  return (
    <section id="about" className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
      <div className="mb-8 max-w-2xl">
        <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          About Summeriz & System Architecture
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
          Encoder–Decoder Sequence-to-Sequence Transformers read the full source document bidirectionally
          and generate concise abstractive summaries token-by-token using beam search — ideal for
          multilingual summarization across English, MSA, and colloquial Egyptian Arabic.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {WORKFLOW_STEPS.map((step) => {
          const Icon = step.icon;
          return (
            <div
              key={step.title}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-blue-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-blue-700"
            >
              <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600/10 text-blue-600 dark:text-blue-400">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">{step.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">{step.desc}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
