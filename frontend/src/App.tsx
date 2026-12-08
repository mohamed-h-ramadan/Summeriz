import { useEffect, useState } from "react";
import { AboutSection } from "./components/AboutSection";
import { Footer } from "./components/Footer";
import { Header } from "./components/Header";
import { Hero } from "./components/Hero";
import { ModelInfoSection } from "./components/ModelInfoSection";
import { Workspace } from "./components/Workspace";
import { fetchHealth, fetchModelInfo } from "./lib/api";
import type { ModelInfoResponse } from "./types/api";

function getInitialTheme(): "light" | "dark" {
  try {
    const saved = window.localStorage.getItem("summeriz_theme");
    if (saved === "dark" || saved === "light") return saved;
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
  } catch {
    // Fallback to light mode in restricted environments
  }
  return "light";
}

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(getInitialTheme);
  const [backendStatus, setBackendStatus] = useState<"online" | "degraded" | "offline">("offline");
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      window.localStorage.setItem("summeriz_theme", theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    let active = true;
    async function loadSystemState() {
      try {
        const [health, info] = await Promise.all([fetchHealth(), fetchModelInfo()]);
        if (!active) return;
        setBackendStatus(health.model_loaded ? "online" : "degraded");
        setModelInfo(info);
      } catch {
        if (active) setBackendStatus("offline");
      }
    }
    loadSystemState();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors duration-200 dark:bg-slate-950 dark:text-slate-100">
      <Header
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        backendStatus={backendStatus}
      />
      <main>
        <Hero />
        <Workspace modelInfo={modelInfo} />
        <ModelInfoSection modelInfo={modelInfo} />
        <AboutSection />
      </main>
      <Footer />
    </div>
  );
}
