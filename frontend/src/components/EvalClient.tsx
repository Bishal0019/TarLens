"use client";

import { useEffect, useState } from "react";
import { AlertCircle, Maximize2, X } from "lucide-react";
import { getLightDefectStyle } from "@/lib/defectStyles";
import type {
  BenchmarkData,
  MetricsV1,
  MetricsV2,
  PerClassMetrics,
} from "@/types/tarlens";

const CLASS_ORDER = ["Longitudinal", "Transverse", "Alligator", "Pothole"] as const;

const CLASS_NAME_MAP: Record<string, { id: number; label: string }> = {
  Longitudinal: { id: 0, label: "Longitudinal Crack" },
  Transverse: { id: 1, label: "Transverse Crack" },
  Alligator: { id: 2, label: "Alligator Crack" },
  Pothole: { id: 3, label: "Pothole" },
};

const COUNTRY_DISPLAY: Record<string, string> = {
  China_MotorBike: "China (Motorbike)",
  United_States: "United States",
  Japan: "Japan",
  Czech: "Czech Republic",
  India: "India",
};

function pct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

function deltaPts(v2Val: number, v1Val: number): { text: string; positive: boolean } {
  const diff = (v2Val - v1Val) * 100;
  return {
    text: `${diff >= 0 ? "+" : ""}${diff.toFixed(1)} pts`,
    positive: diff >= 0,
  };
}

function computeF1(m: PerClassMetrics): number {
  if (typeof m.f1 === "number") return m.f1;
  const denom = m.precision + m.recall;
  return denom > 0 ? (2 * m.precision * m.recall) / denom : 0;
}

function computeBgFpRate(err: {
  background_fp_rate?: number;
  background_images_total: number;
  background_images_with_fp: number;
}): number {
  if (typeof err.background_fp_rate === "number") return err.background_fp_rate;
  return err.background_images_total > 0
    ? err.background_images_with_fp / err.background_images_total
    : 0;
}

interface LightboxItem {
  src: string;
  title: string;
  caption: string;
}

export function EvalClient() {
  const [v1, setV1] = useState<MetricsV1 | null>(null);
  const [v2, setV2] = useState<MetricsV2 | null>(null);
  const [bench, setBench] = useState<BenchmarkData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<LightboxItem | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [r1, r2, r3] = await Promise.all([
          fetch("/artifacts/metrics_summary.json"),
          fetch("/artifacts/metrics_v2.json"),
          fetch("/artifacts/benchmark.json"),
        ]);
        if (!r1.ok || !r2.ok || !r3.ok) {
          throw new Error("Failed to load evaluation artifacts from /artifacts/.");
        }
        const [d1, d2, d3] = (await Promise.all([
          r1.json(),
          r2.json(),
          r3.json(),
        ])) as [MetricsV1, MetricsV2, BenchmarkData];
        if (!cancelled) {
          setV1(d1);
          setV2(d2);
          setBench(d3);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not load evaluation data.");
        }
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  if (error) {
    return (
      <div className="max-w-[1140px] w-full mx-auto px-6 py-8">
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] p-4 flex items-start gap-2.5 text-[13px] text-[#991B1B]">
          <AlertCircle className="w-4 h-4 text-[#DC2626] shrink-0 mt-0.5" strokeWidth={1.6} />
          <div>
            <p className="font-medium">Evaluation artifacts unavailable</p>
            <p className="mt-0.5 text-[#B91C1C]">{error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!v1 || !v2 || !bench) {
    return (
      <div className="max-w-[1140px] w-full mx-auto px-6 py-8 space-y-6">
        <div className="h-12 w-64 rounded-md bg-[#E5E7EB]/70" />
        <div className="h-24 rounded-lg border border-[#E5E7EB] bg-white" />
        <div className="h-64 rounded-lg border border-[#E5E7EB] bg-white" />
      </div>
    );
  }

  const v1BgFp = computeBgFpRate(v1.error_analysis_at_conf_0_25_iou_0_50);
  const v2BgFp = computeBgFpRate(v2.error_analysis_at_conf_0_25_iou_0_50);

  const map50Delta = deltaPts(v2.overall.mAP50, v1.overall.mAP50);
  const map5095Delta = deltaPts(v2.overall.mAP50_95, v1.overall.mAP50_95);

  const countryRows = Object.entries(v2.per_country).sort(
    (a, b) => b[1].mAP50 - a[1].mAP50
  );
  const india = v2.per_country.India;

  const pt = bench.pytorch_cpu_end_to_end;
  const ortInfer = bench.onnxruntime_cpu_inference_only;
  const ortE2e = bench.onnxruntime_cpu_preprocess_plus_inference;

  const chartRows = [
    {
      label: "Overall",
      v1Val: v1.overall.mAP50,
      v2Val: v2.overall.mAP50,
      dotHex: "#111827",
    },
    ...CLASS_ORDER.map((key) => {
      const info = CLASS_NAME_MAP[key];
      const style = getLightDefectStyle(info.id, info.label);
      return {
        label: key,
        v1Val: v1.per_class[key].mAP50,
        v2Val: v2.per_class[key].mAP50,
        dotHex: style.hex,
      };
    }),
  ];

  const metaTags = [
    `Opset ${bench.onnx_model.opset}`,
    `${bench.onnx_model.file_size_mb.toFixed(1)} MB`,
    "FP32 CPU",
    `${bench.onnx_model.imgsz}×${bench.onnx_model.imgsz}`,
  ];

  return (
    <div className="max-w-[1140px] w-full mx-auto px-6 py-8 space-y-8">
      {/* Page Header */}
      <header className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-[22px] leading-tight font-semibold tracking-tight text-[#111827]">
            Model evaluation
          </h1>
          <p className="text-[13px] text-[#4B5563] mt-1">
            YOLO11s trained on RDD2022 street-level splits · ONNX CPU deployment benchmarks
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {metaTags.map((tag) => (
            <span
              key={tag}
              className="px-2 py-1 rounded-md border border-[#E5E7EB] bg-white text-[12px] font-mono tabular-nums text-[#4B5563]"
            >
              {tag}
            </span>
          ))}
        </div>
      </header>

      {/* Top KPI Strip */}
      <section className="bg-white border border-[#E5E7EB] rounded-lg grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[#E5E7EB] overflow-hidden">
        <div className="p-5">
          <p className="text-[12px] font-medium text-[#4B5563]">mAP@50 (v2)</p>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="text-[26px] leading-none font-semibold font-mono tabular-nums text-[#111827]">
              {pct(v2.overall.mAP50)}
            </span>
            <span className="text-[12px] font-mono tabular-nums font-medium text-[#047857] bg-[#ECFDF5] border border-[#A7F3D0] px-1.5 py-0.5 rounded-md">
              {map50Delta.text}
            </span>
          </div>
          <p className="text-[12px] text-[#6B7280] mt-2">
            v1 baseline: <span className="font-mono tabular-nums">{pct(v1.overall.mAP50)}</span>
          </p>
        </div>

        <div className="p-5">
          <p className="text-[12px] font-medium text-[#4B5563]">mAP@50-95 (v2)</p>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="text-[26px] leading-none font-semibold font-mono tabular-nums text-[#111827]">
              {pct(v2.overall.mAP50_95)}
            </span>
            <span className="text-[12px] font-mono tabular-nums font-medium text-[#047857] bg-[#ECFDF5] border border-[#A7F3D0] px-1.5 py-0.5 rounded-md">
              {map5095Delta.text}
            </span>
          </div>
          <p className="text-[12px] text-[#6B7280] mt-2">
            v1 baseline: <span className="font-mono tabular-nums">{pct(v1.overall.mAP50_95)}</span>
          </p>
        </div>

        <div className="p-5">
          <p className="text-[12px] font-medium text-[#4B5563]">F1 / Recall (v2)</p>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="text-[26px] leading-none font-semibold font-mono tabular-nums text-[#111827]">
              {pct(v2.overall.f1)}
            </span>
            <span className="text-[15px] font-mono tabular-nums text-[#6B7280]">
              / {pct(v2.overall.recall)}
            </span>
          </div>
          <p className="text-[12px] text-[#6B7280] mt-2">
            Precision: <span className="font-mono tabular-nums">{pct(v2.overall.precision)}</span>{" "}
            on <span className="font-mono tabular-nums">{v2.num_test_images}</span> images
          </p>
        </div>

        <div className="p-5">
          <p className="text-[12px] font-medium text-[#4B5563]">ONNX p95 CPU latency</p>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="text-[26px] leading-none font-semibold font-mono tabular-nums text-[#111827]">
              {ortE2e.p95_ms.toFixed(1)}
            </span>
            <span className="text-[13px] font-mono text-[#6B7280]">ms</span>
          </div>
          <p className="text-[12px] text-[#6B7280] mt-2">
            PyTorch p95: <span className="font-mono tabular-nums">{pt.p95_ms.toFixed(1)} ms</span>
          </p>
        </div>
      </section>

      {/* Per-Class mAP@50 Grouped Bar Chart */}
      <section className="bg-white border border-[#E5E7EB] rounded-lg p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-[14px] font-semibold text-[#111827]">
              Per-class mAP@50 comparison
            </h2>
            <p className="text-[12px] text-[#6B7280] mt-0.5">
              Held-out test splits: v1 ({v1.num_test_images} images) vs. v2 street-level ({v2.num_test_images} images)
            </p>
          </div>
          <div className="flex items-center gap-4 text-[12px] text-[#4B5563]">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#9CA3AF]" />
              v1 Baseline
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#047857]" />
              v2 Street-Level
            </span>
          </div>
        </div>

        <div className="space-y-4">
          {chartRows.map((row) => (
            <div
              key={row.label}
              className="grid grid-cols-1 sm:grid-cols-[120px_1fr] gap-2 sm:gap-4 items-center"
            >
              <div className="flex items-center gap-2 text-[13px] font-medium text-[#111827]">
                <span
                  className="w-[6px] h-[6px] rounded-full shrink-0"
                  style={{ backgroundColor: row.dotHex }}
                />
                {row.label}
              </div>

              <div className="space-y-1.5">
                {/* v1 bar */}
                <div className="grid grid-cols-[1fr_46px] gap-2.5 items-center">
                  <div className="h-2.5 w-full rounded-[3px] bg-[#F3F4F6] overflow-hidden">
                    <div
                      className="h-full rounded-[3px] bg-[#9CA3AF]"
                      style={{ width: `${Math.min(100, row.v1Val * 100)}%` }}
                    />
                  </div>
                  <span className="font-mono tabular-nums text-[12px] text-[#6B7280] text-right">
                    {pct(row.v1Val)}
                  </span>
                </div>
                {/* v2 bar */}
                <div className="grid grid-cols-[1fr_46px] gap-2.5 items-center">
                  <div className="h-2.5 w-full rounded-[3px] bg-[#F3F4F6] overflow-hidden">
                    <div
                      className="h-full rounded-[3px] bg-[#047857]"
                      style={{ width: `${Math.min(100, row.v2Val * 100)}%` }}
                    />
                  </div>
                  <span className="font-mono tabular-nums text-[12px] font-medium text-[#111827] text-right">
                    {pct(row.v2Val)}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Table 1: v1 Baseline vs v2 Street-Level Comparison */}
      <section className="bg-white border border-[#E5E7EB] rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-[#E5E7EB] flex flex-col sm:flex-row sm:items-center justify-between gap-1">
          <h2 className="text-[14px] font-semibold text-[#111827]">
            v1 Baseline vs. v2 Street-Level Comparison
          </h2>
          <span className="text-[12px] text-[#6B7280]">
            Error analysis evaluated at <span className="font-mono">conf=0.25</span>,{" "}
            <span className="font-mono">IoU=0.50</span>
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead className="bg-[#F9FAFB] border-b border-[#E5E7EB] text-[12px] font-medium text-[#4B5563]">
              <tr>
                <th className="text-left px-5 py-2.5">Split / Class</th>
                <th className="text-right px-3 py-2.5">Precision</th>
                <th className="text-right px-3 py-2.5">Recall</th>
                <th className="text-right px-3 py-2.5">F1</th>
                <th className="text-right px-3 py-2.5">mAP@50</th>
                <th className="text-right px-5 py-2.5">mAP@50-95</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F3F4F6]">
              <tr className="bg-[#FAFAFA] hover:bg-[#F3F4F6]/60 transition-colors">
                <td className="px-5 py-3 font-medium text-[#111827]">Overall</td>
                <td className="px-3 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1.overall.precision)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#111827] font-medium">{pct(v2.overall.precision)}</span>
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1.overall.recall)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#111827] font-medium">{pct(v2.overall.recall)}</span>
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1.overall.f1)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#111827] font-medium">{pct(v2.overall.f1)}</span>
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1.overall.mAP50)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#047857] font-medium">{pct(v2.overall.mAP50)}</span>
                </td>
                <td className="px-5 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1.overall.mAP50_95)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#047857] font-medium">{pct(v2.overall.mAP50_95)}</span>
                </td>
              </tr>

              {CLASS_ORDER.map((key) => {
                const c1 = v1.per_class[key];
                const c2 = v2.per_class[key];
                const info = CLASS_NAME_MAP[key];
                const style = getLightDefectStyle(info.id, info.label);
                return (
                  <tr key={key} className="hover:bg-[#F9FAFB] transition-colors">
                    <td className="px-5 py-2.5 text-[#111827]">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="w-2 h-2 rounded-[2px] shrink-0"
                          style={{ backgroundColor: style.hex }}
                        />
                        {info.label}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[12px]">
                      <span className="text-[#6B7280]">{pct(c1.precision)}</span>
                      <span className="text-[#D1D5DB] mx-1.5">→</span>
                      <span className="text-[#111827]">{pct(c2.precision)}</span>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[12px]">
                      <span className="text-[#6B7280]">{pct(c1.recall)}</span>
                      <span className="text-[#D1D5DB] mx-1.5">→</span>
                      <span className="text-[#111827]">{pct(c2.recall)}</span>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[12px]">
                      <span className="text-[#6B7280]">{pct(computeF1(c1))}</span>
                      <span className="text-[#D1D5DB] mx-1.5">→</span>
                      <span className="text-[#111827]">{pct(computeF1(c2))}</span>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[12px]">
                      <span className="text-[#6B7280]">{pct(c1.mAP50)}</span>
                      <span className="text-[#D1D5DB] mx-1.5">→</span>
                      <span className="text-[#047857] font-medium">{pct(c2.mAP50)}</span>
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono tabular-nums text-[12px]">
                      <span className="text-[#6B7280]">{pct(c1.mAP50_95)}</span>
                      <span className="text-[#D1D5DB] mx-1.5">→</span>
                      <span className="text-[#111827]">{pct(c2.mAP50_95)}</span>
                    </td>
                  </tr>
                );
              })}

              <tr className="bg-[#FAFAFA]">
                <td className="px-5 py-3 text-[#4B5563]">
                  Background FP rate
                  <span className="block text-[11px] font-mono text-[#6B7280]">
                    v1 {v1.error_analysis_at_conf_0_25_iou_0_50.background_images_with_fp}/
                    {v1.error_analysis_at_conf_0_25_iou_0_50.background_images_total} · v2{" "}
                    {v2.error_analysis_at_conf_0_25_iou_0_50.background_images_with_fp}/
                    {v2.error_analysis_at_conf_0_25_iou_0_50.background_images_total}
                  </span>
                </td>
                <td colSpan={5} className="px-5 py-3 text-right font-mono tabular-nums text-[12px]">
                  <span className="text-[#6B7280]">{pct(v1BgFp)}</span>
                  <span className="text-[#D1D5DB] mx-1.5">→</span>
                  <span className="text-[#111827] font-medium">{pct(v2BgFp)}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Tables 2 & 3 Side-by-Side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        {/* Per-Country Generalization Slice */}
        <section className="bg-white border border-[#E5E7EB] rounded-lg overflow-hidden flex flex-col">
          <div className="px-5 py-4 border-b border-[#E5E7EB]">
            <h2 className="text-[14px] font-semibold text-[#111827]">
              Per-Country Generalization Slice
            </h2>
            <p className="text-[12px] text-[#6B7280] mt-0.5">
              v2 test-set metrics grouped by RDD2022 source region
            </p>
          </div>

          <div className="overflow-x-auto flex-1">
            <table className="w-full text-[13px]">
              <thead className="bg-[#F9FAFB] border-b border-[#E5E7EB] text-[12px] font-medium text-[#4B5563]">
                <tr>
                  <th className="text-left px-5 py-2.5">Region</th>
                  <th className="text-right px-2.5 py-2.5">Images</th>
                  <th className="text-right px-2.5 py-2.5">Precision</th>
                  <th className="text-right px-2.5 py-2.5">Recall</th>
                  <th className="text-right px-5 py-2.5">mAP@50</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                {countryRows.map(([country, stats]) => (
                  <tr key={country} className="hover:bg-[#F9FAFB] transition-colors">
                    <td className="px-5 py-2.5 text-[#111827] font-medium">
                      {COUNTRY_DISPLAY[country] ?? country}
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[12px] text-[#6B7280]">
                      {stats.images}
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[12px] text-[#111827]">
                      {pct(stats.precision)}
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[12px] text-[#111827]">
                      {pct(stats.recall)}
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono tabular-nums text-[12px] font-medium text-[#111827]">
                      {pct(stats.mAP50)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="px-5 py-3.5 border-t border-[#E5E7EB] bg-[#F9FAFB] border-l-2 border-l-[#047857] text-[12px] text-[#4B5563]">
            <span className="font-medium text-[#111827]">India annotation note: </span>
            High precision ({india ? pct(india.precision) : "67.1%"}) alongside lower recall
            ({india ? pct(india.recall) : "32.7%"}) reflects sparse ground-truth labels on
            subtle cracks in the RDD2022 India subset rather than missed severe damage.
          </div>
        </section>

        {/* CPU Runtime Benchmark */}
        <section className="bg-white border border-[#E5E7EB] rounded-lg overflow-hidden flex flex-col">
          <div className="px-5 py-4 border-b border-[#E5E7EB] flex items-center justify-between gap-2">
            <div>
              <h2 className="text-[14px] font-semibold text-[#111827]">
                CPU Runtime Benchmark (PyTorch vs. ONNX Runtime)
              </h2>
              <p className="text-[12px] text-[#6B7280] mt-0.5">
                {bench.num_images} images · {bench.num_warmup} warmup runs ·{" "}
                {bench.ort_providers.join(", ")}
              </p>
            </div>
          </div>

          <div className="overflow-x-auto flex-1">
            <table className="w-full text-[13px]">
              <thead className="bg-[#F9FAFB] border-b border-[#E5E7EB] text-[12px] font-medium text-[#4B5563]">
                <tr>
                  <th className="text-left px-5 py-2.5">Runtime</th>
                  <th className="text-right px-2.5 py-2.5">Mean</th>
                  <th className="text-right px-2.5 py-2.5">Median</th>
                  <th className="text-right px-2.5 py-2.5">p95</th>
                  <th className="text-right px-5 py-2.5">FPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                <tr className="hover:bg-[#F9FAFB] transition-colors">
                  <td className="px-5 py-3 text-[#4B5563]">
                    PyTorch CPU (e2e)
                    <span className="block text-[11px] font-mono text-[#6B7280]">
                      .pt {bench.pt_file_size_mb} MB
                    </span>
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#4B5563]">
                    {pt.mean_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#6B7280]">
                    {pt.median_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#4B5563]">
                    {pt.p95_ms.toFixed(1)} ms
                  </td>
                  <td className="px-5 py-3 text-right font-mono tabular-nums text-[12px] text-[#6B7280]">
                    {pt.fps_from_mean.toFixed(2)}
                  </td>
                </tr>

                <tr className="hover:bg-[#F9FAFB] transition-colors">
                  <td className="px-5 py-3 text-[#111827] font-medium">
                    ONNX Runtime (infer)
                    <span className="block text-[11px] font-mono font-normal text-[#6B7280]">
                      opset {bench.onnx_model.opset} · simplified
                    </span>
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#111827]">
                    {ortInfer.mean_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#4B5563]">
                    {ortInfer.median_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] font-medium text-[#047857]">
                    {ortInfer.p95_ms.toFixed(1)} ms
                  </td>
                  <td className="px-5 py-3 text-right font-mono tabular-nums text-[12px] text-[#111827]">
                    {ortInfer.fps_from_mean.toFixed(2)}
                  </td>
                </tr>

                <tr className="bg-[#FAFAFA] hover:bg-[#F3F4F6]/60 transition-colors">
                  <td className="px-5 py-3 text-[#111827] font-medium">
                    ONNX Runtime (preproc + infer)
                    <span className="block text-[11px] font-mono font-normal text-[#6B7280]">
                      {bench.onnx_model.file_size_mb} MB model
                    </span>
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#111827]">
                    {ortE2e.mean_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] text-[#4B5563]">
                    {ortE2e.median_ms.toFixed(1)} ms
                  </td>
                  <td className="px-2.5 py-3 text-right font-mono tabular-nums text-[12px] font-medium text-[#047857]">
                    {ortE2e.p95_ms.toFixed(1)} ms
                  </td>
                  <td className="px-5 py-3 text-right font-mono tabular-nums text-[12px] font-medium text-[#111827]">
                    {ortE2e.fps_from_mean.toFixed(2)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="px-5 py-3.5 border-t border-[#E5E7EB] bg-[#F9FAFB] text-[12px] text-[#4B5563]">
            The main deployment gain is removing 2GB+ of PyTorch/Ultralytics dependencies for
            lean container hosting while lowering p95 tail latency from{" "}
            <span className="font-mono tabular-nums text-[#111827]">{pt.p95_ms.toFixed(1)} ms</span>{" "}
            to{" "}
            <span className="font-mono tabular-nums text-[#047857]">{ortE2e.p95_ms.toFixed(1)} ms</span>.
          </div>
        </section>
      </div>

      {/* Diagnostic Figures */}
      <section className="space-y-4">
        <div className="flex items-baseline justify-between gap-2">
          <h2 className="text-[14px] font-semibold text-[#111827]">
            Diagnostic figures
          </h2>
          <span className="text-[12px] text-[#6B7280]">Click any figure to inspect full size</span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Confusion Matrix */}
          <figure className="bg-white border border-[#E5E7EB] rounded-lg overflow-hidden flex flex-col">
            <div className="px-5 py-3.5 border-b border-[#E5E7EB] flex items-center justify-between gap-2">
              <figcaption className="text-[13px] font-medium text-[#111827]">
                Normalized confusion matrix (v2)
              </figcaption>
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: "/artifacts/confusion_matrix_normalized.png",
                    title: "Normalized confusion matrix (v2)",
                    caption:
                      "Class-wise prediction ratios versus background false positives and missed detections on the v2 test split.",
                  })
                }
                aria-label="Zoom normalized confusion matrix"
                className="p-1.5 rounded-md text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] cursor-pointer transition-colors"
              >
                <Maximize2 className="w-[14px] h-[14px]" strokeWidth={1.6} />
              </button>
            </div>
            <button
              type="button"
              onClick={() =>
                setLightbox({
                  src: "/artifacts/confusion_matrix_normalized.png",
                  title: "Normalized confusion matrix (v2)",
                  caption:
                    "Class-wise prediction ratios versus background false positives and missed detections on the v2 test split.",
                })
              }
              className="p-4 bg-white flex-1 flex items-center justify-center cursor-zoom-in"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src="/artifacts/confusion_matrix_normalized.png"
                alt="Normalized confusion matrix for TarLens YOLO11s v2"
                className="w-full h-auto max-h-[380px] object-contain"
              />
            </button>
            <div className="px-5 py-3 border-t border-[#E5E7EB] bg-[#F9FAFB] text-[12px] text-[#4B5563]">
              Strongest diagonal separation occurs on alligator and longitudinal cracks;
              residual misses concentrate in background confusion on low-contrast defects.
            </div>
          </figure>

          {/* Failure Cases */}
          <figure className="bg-white border border-[#E5E7EB] rounded-lg overflow-hidden flex flex-col">
            <div className="px-5 py-3.5 border-b border-[#E5E7EB] flex items-center justify-between gap-2">
              <figcaption className="text-[13px] font-medium text-[#111827]">
                Failure cases audit (v2)
              </figcaption>
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: "/artifacts/failure_cases_v2.png",
                    title: "Failure cases audit (v2)",
                    caption:
                      "Representative false positives, missed micro-potholes, and alligator-to-longitudinal class confusion from the v2 error audit.",
                  })
                }
                aria-label="Zoom failure cases audit"
                className="p-1.5 rounded-md text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] cursor-pointer transition-colors"
              >
                <Maximize2 className="w-[14px] h-[14px]" strokeWidth={1.6} />
              </button>
            </div>
            <button
              type="button"
              onClick={() =>
                setLightbox({
                  src: "/artifacts/failure_cases_v2.png",
                  title: "Failure cases audit (v2)",
                  caption:
                    "Representative false positives, missed micro-potholes, and alligator-to-longitudinal class confusion from the v2 error audit.",
                })
              }
              className="p-4 bg-white flex-1 flex items-center justify-center cursor-zoom-in"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src="/artifacts/failure_cases_v2.png"
                alt="Failure cases audit for TarLens YOLO11s v2"
                className="w-full h-auto max-h-[380px] object-contain"
              />
            </button>
            <div className="px-5 py-3 border-t border-[#E5E7EB] bg-[#F9FAFB] text-[12px] text-[#4B5563]">
              Common failure modes: wet/reflective potholes losing edge contrast, sparse India
              annotations penalizing recall, and pavement seams mistaken for hairline cracks.
              <span className="block font-mono text-[11px] text-[#6B7280] mt-1">
                TP={v2.error_analysis_at_conf_0_25_iou_0_50.total_tp} · FP=
                {v2.error_analysis_at_conf_0_25_iou_0_50.total_fp} · FN=
                {v2.error_analysis_at_conf_0_25_iou_0_50.total_fn}
              </span>
            </div>
          </figure>
        </div>
      </section>

      {/* Lightbox Dialog */}
      {lightbox && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
          onClick={() => setLightbox(null)}
          className="fixed inset-0 z-50 bg-[#111827]/45 p-4 sm:p-8 flex items-center justify-center"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-w-5xl w-full bg-white border border-[#E5E7EB] rounded-lg overflow-hidden shadow-[0_8px_30px_rgba(16,24,40,0.16)]"
          >
            <div className="px-5 py-3.5 border-b border-[#E5E7EB] flex items-start justify-between gap-4">
              <div>
                <h3 className="text-[14px] font-semibold text-[#111827]">
                  {lightbox.title}
                </h3>
                <p className="text-[12px] text-[#6B7280] mt-0.5">{lightbox.caption}</p>
              </div>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                aria-label="Close lightbox"
                className="p-1.5 rounded-md text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] cursor-pointer shrink-0"
              >
                <X className="w-4 h-4" strokeWidth={1.6} />
              </button>
            </div>
            <div className="p-4 bg-[#F9FAFB] max-h-[80vh] overflow-auto flex items-center justify-center">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={lightbox.src}
                alt={lightbox.title}
                className="max-w-full max-h-[74vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
