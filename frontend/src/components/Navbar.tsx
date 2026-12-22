"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { API_BASE_URL, checkHealth } from "@/lib/api";
import type { HealthResponse } from "@/types/tarlens";

type BackendStatus = "checking" | "online" | "offline";

export function Navbar() {
  const pathname = usePathname();
  const [status, setStatus] = useState<BackendStatus>("checking");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [errorHint, setErrorHint] = useState<string>("");

  const probe = useCallback(async () => {
    setStatus("checking");
    try {
      const data = await checkHealth(6000);
      setHealth(data);
      setErrorHint("");
      setStatus("online");
    } catch (err) {
      setHealth(null);
      setErrorHint(err instanceof Error ? err.message : "Backend unreachable");
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    let active = true;
    const run = async () => {
      try {
        const data = await checkHealth(6000);
        if (!active) return;
        setHealth(data);
        setErrorHint("");
        setStatus("online");
      } catch (err) {
        if (!active) return;
        setHealth(null);
        setErrorHint(err instanceof Error ? err.message : "Backend unreachable");
        setStatus("offline");
      }
    };
    void run();
    const interval = setInterval(() => {
      void run();
    }, 30000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const isInspector = pathname === "/";
  const isEval = pathname.startsWith("/eval");

  const statusTooltip =
    status === "online" && health
      ? `API ready (${API_BASE_URL}) · ${health.providers.join(", ")} · input ${JSON.stringify(
          health.input_shape
        )} · Click to recheck`
      : status === "offline"
        ? `${errorHint || `API offline (${API_BASE_URL})`} · Click to retry`
        : `Checking ${API_BASE_URL}/health`;

  const dotColor =
    status === "online" ? "#059669" : status === "offline" ? "#DC2626" : "#D97706";

  const statusLabel =
    status === "online" ? "API ready" : status === "offline" ? "Offline" : "Checking";

  return (
    <header className="sticky top-0 z-40 h-[52px] shrink-0 bg-white border-b border-[#E5E7EB]">
      <div className="h-full w-full px-4 sm:px-5 flex items-center justify-between gap-4">
        {/* Left: Wordmark + Inline Navigation */}
        <div className="flex items-center h-full gap-6 min-w-0">
          <Link href="/" className="flex items-center gap-2 shrink-0">
            <svg
              width="18"
              height="18"
              viewBox="0 0 18 18"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <path
                d="M2.5 15.5L6.2 2.5H11.8L15.5 15.5"
                stroke="#111827"
                strokeWidth="1.6"
                strokeLinecap="square"
                strokeLinejoin="miter"
              />
              <path
                d="M9 4.5V7.5M9 10.5V13.5"
                stroke="#111827"
                strokeWidth="1.4"
                strokeLinecap="square"
              />
              <circle cx="13.5" cy="4.2" r="2" fill="#059669" />
            </svg>
            <span className="text-[15px] font-semibold tracking-tight text-[#111827]">
              TarLens
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="flex items-center h-full gap-5">
            <Link
              href="/"
              className={`relative h-full inline-flex items-center text-[13px] font-medium transition-colors whitespace-nowrap ${
                isInspector
                  ? "text-[#111827]"
                  : "text-[#6B7280] hover:text-[#111827]"
              }`}
            >
              Inspector
              {isInspector && (
                <span
                  aria-hidden="true"
                  className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#111827]"
                />
              )}
            </Link>

            <Link
              href="/eval"
              className={`relative h-full inline-flex items-center text-[13px] font-medium transition-colors whitespace-nowrap ${
                isEval ? "text-[#111827]" : "text-[#6B7280] hover:text-[#111827]"
              }`}
            >
              Evaluation
              {isEval && (
                <span
                  aria-hidden="true"
                  className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#111827]"
                />
              )}
            </Link>

            <span
              title="Planned for Phase 2"
              aria-disabled="true"
              className="hidden sm:inline-flex items-center h-full text-[13px] font-medium text-[#9CA3AF] cursor-default select-none whitespace-nowrap"
            >
              Live Map
            </span>

            <span
              title="Planned for Phase 3"
              aria-disabled="true"
              className="hidden sm:inline-flex items-center h-full text-[13px] font-medium text-[#9CA3AF] cursor-default select-none whitespace-nowrap"
            >
              Dispatch
            </span>
          </nav>
        </div>

        {/* Right: Minimal Static Backend Status Indicator */}
        <button
          type="button"
          onClick={() => {
            void probe();
          }}
          title={statusTooltip}
          className="inline-flex items-center gap-2 text-[12px] font-medium text-[#4B5563] hover:text-[#111827] transition-colors shrink-0 cursor-pointer whitespace-nowrap"
        >
          <span
            aria-hidden="true"
            className="w-[6px] h-[6px] rounded-full shrink-0"
            style={{ backgroundColor: dotColor }}
          />
          <span>{statusLabel}</span>
        </button>
      </div>
    </header>
  );
}
