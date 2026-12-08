import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

describe("Summeriz 2.0 Frontend", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
    globalThis.fetch = vi.fn().mockRejectedValue(new Error("offline"));
  });

  it("renders hero headline, workspace, and verified L4 evaluation table", () => {
    render(<App />);
    expect(screen.getByText(/Turn Long Text into Clear, Meaningful Summaries/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Source Document/i)).toBeInTheDocument();
    expect(screen.getByText(/34\.02/)).toBeInTheDocument();
    expect(screen.getByText(/31\.28/)).toBeInTheDocument();
  });

  it("toggles between light and dark theme and persists preference", () => {
    render(<App />);
    const toggleBtn = screen.getByRole("button", { name: /Toggle color theme/i });
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    fireEvent.click(toggleBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem("summeriz_theme")).toBe("dark");

    fireEvent.click(toggleBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(window.localStorage.getItem("summeriz_theme")).toBe("light");
  });

  it("updates live token counter and enforces single-pass 512 token validation", () => {
    render(<App />);
    const textarea = screen.getByLabelText(/Source Document/i);
    fireEvent.change(textarea, { target: { value: "Hello world from Summeriz 2.0" } });
    expect(screen.getByTestId("token-counter").textContent).toContain("/ 512 tokens");

    // Exceed 512 tokens
    const longText = Array(420).fill("renewable").join(" ");
    fireEvent.change(textarea, { target: { value: longText } });
    expect(screen.getByText(/Summeriz never silently truncates text/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Summarize$/i })).toBeDisabled();
  });

  it("submits text to /api/summarize and displays summary + metrics", async () => {
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/api/summarize")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              success: true,
              summary: "Europe accelerated renewable energy adoption.",
              language: "english",
              detected_language: "english",
              input_tokens: 120,
              summary_tokens: 12,
              max_input_tokens: 512,
              max_summary_tokens: 96,
              compression_ratio: 90.0,
              chunks_used: 1,
              processing_time_ms: 420.5,
              model: "facebook/mbart-large-50 (exp2_l4_scaled_22k_lr25e5_d015)",
            }),
        });
      }
      return Promise.reject(new Error("offline"));
    });

    render(<App />);
    const textarea = screen.getByLabelText(/Source Document/i);
    fireEvent.change(textarea, { target: { value: "Renewable energy adoption across Europe accelerated." } });
    fireEvent.click(screen.getByRole("button", { name: /^Summarize$/i }));

    await waitFor(() => {
      expect(screen.getByText("Europe accelerated renewable energy adoption.")).toBeInTheDocument();
    });
    expect(screen.getByText("90%")).toBeInTheDocument();
  });
});
