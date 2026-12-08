import type {
  HealthResponse,
  LanguageOption,
  ModelInfoResponse,
  SummarizeRequest,
  SummarizeResponse,
  TokenizeResponse,
} from "../types/api";

import { API_BASE_URL } from "./config";

export { API_BASE_URL };

async function apiFetch<T>(path: string, init?: RequestInit, timeoutMs = 60000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        ...(init?.headers || {}),
      },
      signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg =
        data?.error?.message ||
        data?.detail ||
        `Request failed with HTTP ${res.status}.`;
      throw new Error(msg);
    }
    return data as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("Request timed out while waiting for the summarization backend.");
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/health", { method: "GET" }, 10000);
}

export function fetchModelInfo(): Promise<ModelInfoResponse> {
  return apiFetch<ModelInfoResponse>("/api/model-info", { method: "GET" }, 10000);
}

export function tokenizeText(text: string, language: LanguageOption): Promise<TokenizeResponse> {
  return apiFetch<TokenizeResponse>(
    "/api/tokenize",
    { method: "POST", body: JSON.stringify({ text, language }) },
    8000
  );
}

export function summarizeText(payload: SummarizeRequest): Promise<SummarizeResponse> {
  return apiFetch<SummarizeResponse>(
    "/api/summarize",
    { method: "POST", body: JSON.stringify(payload) },
    90000
  );
}

export function estimateTokensLocally(text: string, language: LanguageOption): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  const words = trimmed.split(/\s+/).length;
  const hasArabic = /[\u0600-\u06FF]/.test(trimmed);
  const fertility =
    language === "english" || (!hasArabic && language === "auto")
      ? 1.41
      : language === "egyptian"
        ? 1.9
        : 1.71;
  return Math.max(1, Math.round(words * fertility)) + 3;
}
