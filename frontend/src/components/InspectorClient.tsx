"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Download,
  ImageUp,
  Loader2,
  MapPin,
  Upload,
  X,
} from "lucide-react";
import {
  InspectorCanvas,
  type InspectorCanvasHandle,
} from "@/components/InspectorCanvas";
import { predictRoadDamage } from "@/lib/api";
import {
  LIGHT_DEFECT_CLASSES,
  getLightDefectStyle,
  getLightSeverityStyle,
} from "@/lib/defectStyles";
import { computeSeverity } from "@/lib/severity";
import type { PredictResponse, SampleImage } from "@/types/tarlens";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp"]);
const INFERENCE_BASE_CONF = 0.15;
const INFERENCE_IOU = 0.45;
const DEFAULT_SLIDER_CONF = 0.35;

interface InspectorClientProps {
  samples: SampleImage[];
}

export function InspectorClient({ samples }: InspectorClientProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasHandleRef = useRef<InspectorCanvasHandle | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);

  const [confThreshold, setConfThreshold] = useState<number>(DEFAULT_SLIDER_CONF);
  const [showBoxes, setShowBoxes] = useState(true);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);

  useEffect(() => {
    return () => {
      if (imageUrl && imageUrl.startsWith("blob:")) {
        URL.revokeObjectURL(imageUrl);
      }
    };
  }, [imageUrl]);

  const runInspection = useCallback(async (file: File) => {
    setError(null);

    const normalizedType = file.type.toLowerCase();
    if (!ALLOWED_TYPES.has(normalizedType)) {
      setError("Unsupported file type. Upload a JPG, PNG, or WebP road image.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      setError(`File is ${sizeMb} MB, exceeding the 10 MB upload limit.`);
      return;
    }

    const nextUrl = URL.createObjectURL(file);
    setImageUrl((prev) => {
      if (prev && prev.startsWith("blob:")) {
        URL.revokeObjectURL(prev);
      }
      return nextUrl;
    });
    setFileName(file.name);
    setPrediction(null);
    setHoveredIndex(null);
    setSelectedIndex(null);
    setShowBoxes(true);
    setIsLoading(true);

    try {
      const result = await predictRoadDamage(
        file,
        INFERENCE_BASE_CONF,
        INFERENCE_IOU
      );
      setPrediction(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect image.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void runInspection(file);
    }
    e.target.value = "";
  };

  const handleSampleLoad = async (sample: SampleImage) => {
    setError(null);
    try {
      const res = await fetch(sample.url);
      if (!res.ok) throw new Error(`Failed to fetch sample (${res.status}).`);
      const blob = await res.blob();
      const file = new File([blob], sample.name, {
        type: blob.type || "image/jpeg",
      });
      await runInspection(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load sample image.");
    }
  };

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const pasted = item.getAsFile();
          if (pasted) {
            event.preventDefault();
            const ext = pasted.type.split("/")[1] || "png";
            const file = new File([pasted], `clipboard-${Date.now()}.${ext}`, {
              type: pasted.type,
            });
            void runInspection(file);
            return;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [runInspection]);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void runInspection(file);
    }
  };

  const filteredDetections = useMemo(() => {
    if (!prediction) return [];
    return prediction.detections
      .filter((d) => d.confidence >= confThreshold)
      .sort((a, b) => b.confidence - a.confidence);
  }, [prediction, confThreshold]);

  const severity = useMemo(
    () => computeSeverity(filteredDetections),
    [filteredDetections]
  );
  const severityStyle = getLightSeverityStyle(severity.level);

  const classCounts = useMemo(() => {
    const counts = new Map<number, number>();
    for (const d of filteredDetections) {
      counts.set(d.class_id, (counts.get(d.class_id) ?? 0) + 1);
    }
    return counts;
  }, [filteredDetections]);

  const totalRawDetections = prediction?.detections.length ?? 0;
  const activeIndex = hoveredIndex !== null ? hoveredIndex : selectedIndex;
  const sliderPct = ((confThreshold - 0.2) / (0.9 - 0.2)) * 100;

  return (
    <div className="w-full lg:h-[calc(100vh-52px)] lg:overflow-hidden grid grid-cols-1 lg:grid-cols-[1fr_360px]">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={handleFileChange}
      />

      {/* Left Column: Inspection Stage */}
      <section className="flex flex-col min-w-0 min-h-0 stage-dot-grid">
        {/* Compact Top Toolbar */}
        <div className="h-auto min-h-[48px] shrink-0 bg-white border-b border-[#E5E7EB] px-4 py-2 lg:py-0 flex flex-wrap lg:flex-nowrap items-center justify-between gap-3">
          {/* File meta */}
          <div className="flex items-center gap-2 min-w-0">
            {imageUrl ? (
              <>
                <span className="text-[13px] font-medium text-[#111827] truncate max-w-[180px] xl:max-w-[260px]">
                  {fileName}
                </span>
                {prediction && (
                  <span className="text-[12px] font-mono tabular-nums text-[#6B7280] whitespace-nowrap shrink-0">
                    {prediction.image_width}×{prediction.image_height} px
                  </span>
                )}
              </>
            ) : (
              <span className="text-[12px] text-[#6B7280] whitespace-nowrap">
                No image loaded
              </span>
            )}
          </div>

          {/* Controls row */}
          <div className="flex flex-wrap sm:flex-nowrap items-center gap-2.5 whitespace-nowrap">
            {/* Segmented Toggle */}
            <div
              role="group"
              aria-label="Overlay mode"
              className="inline-flex items-center bg-[#F1F3F5] p-0.5 rounded-md border border-[#E5E7EB]"
            >
              <button
                type="button"
                onClick={() => setShowBoxes(true)}
                disabled={!prediction}
                className={`h-[26px] px-2.5 rounded-[5px] text-[12px] font-medium transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                  showBoxes
                    ? "bg-white text-[#111827] shadow-[0_1px_2px_rgba(16,24,40,0.05)]"
                    : "text-[#4B5563] hover:text-[#111827]"
                }`}
              >
                Annotated
              </button>
              <button
                type="button"
                onClick={() => setShowBoxes(false)}
                disabled={!prediction}
                className={`h-[26px] px-2.5 rounded-[5px] text-[12px] font-medium transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                  !showBoxes
                    ? "bg-white text-[#111827] shadow-[0_1px_2px_rgba(16,24,40,0.05)]"
                    : "text-[#4B5563] hover:text-[#111827]"
                }`}
              >
                Original
              </button>
            </div>

            <span className="hidden sm:block h-4 w-px bg-[#E5E7EB]" aria-hidden="true" />

            {/* Inline Confidence Slider */}
            <div className="flex items-center gap-2">
              <label
                htmlFor="confidence-slider"
                className="text-[12px] font-medium text-[#4B5563]"
              >
                Confidence
              </label>
              <input
                id="confidence-slider"
                type="range"
                min={0.2}
                max={0.9}
                step={0.01}
                value={confThreshold}
                onChange={(e) => {
                  setConfThreshold(Number(e.target.value));
                  setSelectedIndex(null);
                }}
                className="conf-slider w-[88px] xl:w-[108px]"
                style={{
                  background: `linear-gradient(to right, #111827 0%, #111827 ${sliderPct}%, #E5E7EB ${sliderPct}%, #E5E7EB 100%)`,
                }}
              />
              <span className="font-mono tabular-nums text-[12px] font-medium text-[#111827] w-[34px] text-right">
                {confThreshold.toFixed(2)}
              </span>
              <span className="font-mono tabular-nums text-[11px] text-[#6B7280] w-[36px] text-right">
                {prediction ? `${filteredDetections.length}/${totalRawDetections}` : "0/0"}
              </span>
            </div>

            <span className="hidden sm:block h-4 w-px bg-[#E5E7EB]" aria-hidden="true" />

            {/* Action buttons */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  const base = fileName.replace(/\.[^.]+$/, "") || "tarlens";
                  canvasHandleRef.current?.downloadAnnotatedPng(
                    `${base}-tarlens.png`
                  );
                }}
                disabled={!prediction}
                className="h-8 px-2.5 inline-flex items-center gap-1.5 text-[12px] font-medium text-[#111827] bg-white border border-[#E5E7EB] rounded-md hover:bg-[#F9FAFB] hover:border-[#D1D5DB] disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                <Download className="w-[14px] h-[14px] text-[#4B5563]" strokeWidth={1.6} />
                Export PNG
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="h-8 px-2.5 inline-flex items-center gap-1.5 text-[12px] font-medium text-[#111827] bg-white border border-[#E5E7EB] rounded-md hover:bg-[#F9FAFB] hover:border-[#D1D5DB] cursor-pointer transition-colors"
              >
                <Upload className="w-[14px] h-[14px] text-[#4B5563]" strokeWidth={1.6} />
                Replace
              </button>
            </div>
          </div>
        </div>

        {/* Inline Dismissible Error Bar */}
        {error && (
          <div
            role="alert"
            className="shrink-0 bg-[#FEF2F2] border-b border-[#FECACA] px-4 py-2 flex items-center justify-between gap-3 text-[12px] text-[#991B1B]"
          >
            <div className="flex items-center gap-2 min-w-0">
              <AlertCircle className="w-[14px] h-[14px] text-[#DC2626] shrink-0" strokeWidth={1.6} />
              <span className="truncate">{error}</span>
            </div>
            <button
              type="button"
              onClick={() => setError(null)}
              aria-label="Dismiss error"
              className="p-0.5 rounded hover:bg-[#FEE2E2] text-[#B91C1C] cursor-pointer shrink-0"
            >
              <X className="w-[14px] h-[14px]" strokeWidth={1.6} />
            </button>
          </div>
        )}

        {/* Canvas Viewport */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className="relative flex-1 min-h-[360px] lg:min-h-0 flex items-center justify-center p-5 overflow-hidden"
        >
          {!imageUrl ? (
            <div
              className={`max-w-lg w-full bg-white border border-dashed rounded-lg p-10 text-center transition-colors ${
                isDragging ? "border-[#111827] bg-[#FAFAFA]" : "border-[#D1D5DB]"
              }`}
            >
              <div className="mx-auto w-10 h-10 rounded-md bg-[#F3F4F6] flex items-center justify-center text-[#4B5563] mb-4">
                <ImageUp className="w-5 h-5" strokeWidth={1.6} />
              </div>
              <h1 className="text-[15px] font-semibold text-[#111827]">
                Drop a road image to inspect
              </h1>
              <p className="text-[13px] text-[#6B7280] mt-1.5">
                Supports JPG, PNG, or WebP up to 10 MB · Paste with Ctrl+V
              </p>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-5 h-9 px-4 inline-flex items-center justify-center rounded-md bg-[#111827] hover:bg-[#1F2937] text-white text-[13px] font-medium cursor-pointer transition-colors"
              >
                Select image
              </button>

              {samples.length > 0 && (
                <div className="mt-6 pt-5 border-t border-[#E5E7EB]">
                  <p className="text-[12px] text-[#6B7280] mb-2.5">
                    Or load a sample image
                  </p>
                  <div className="flex flex-wrap items-center justify-center gap-1.5">
                    {samples.map((sample) => (
                      <button
                        key={sample.url}
                        type="button"
                        onClick={() => {
                          void handleSampleLoad(sample);
                        }}
                        className="h-7 px-2.5 rounded-md border border-[#E5E7EB] bg-[#F9FAFB] hover:bg-[#F1F3F5] hover:border-[#D1D5DB] text-[12px] font-medium text-[#374151] cursor-pointer transition-colors"
                      >
                        {sample.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <>
              <InspectorCanvas
                ref={canvasHandleRef}
                imageUrl={imageUrl}
                apiWidth={prediction?.image_width}
                apiHeight={prediction?.image_height}
                detections={filteredDetections}
                showBoxes={showBoxes}
                activeIndex={activeIndex}
                onHoverChange={setHoveredIndex}
                onSelectChange={(idx) =>
                  setSelectedIndex((prev) => (prev === idx ? null : idx))
                }
              />

              {isLoading && (
                <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                  <div className="inline-flex items-center gap-2 bg-white border border-[#E5E7EB] rounded-md px-3.5 py-2 shadow-[0_1px_2px_rgba(16,24,40,0.05)] text-[12px] font-medium text-[#111827]">
                    <Loader2
                      className="w-[14px] h-[14px] animate-spin text-[#4B5563]"
                      strokeWidth={1.6}
                    />
                    <span>Running ONNX inference...</span>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* Right Column: Flush Inspector Panel */}
      <aside className="bg-white border-t lg:border-t-0 lg:border-l border-[#E5E7EB] flex flex-col min-h-0 lg:overflow-hidden divide-y divide-[#E5E7EB]">
        {/* 1. Condition score */}
        <div className="p-4 shrink-0 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-[#4B5563]">
              Condition score
            </span>
            <span
              className="px-2 py-0.5 rounded-md text-[11px] font-medium border"
              style={{
                backgroundColor: prediction ? severityStyle.badgeBg : "#F3F4F6",
                color: prediction ? severityStyle.badgeText : "#6B7280",
                borderColor: prediction ? severityStyle.badgeBorder : "#E5E7EB",
              }}
            >
              {prediction ? severityStyle.label : "Pending"}
            </span>
          </div>

          <div className="flex items-baseline gap-1.5">
            <span className="text-[28px] leading-none font-semibold font-mono tabular-nums text-[#111827]">
              {prediction ? severity.score.toFixed(1) : "—"}
            </span>
            <span className="text-[13px] font-mono text-[#6B7280]">/ 100</span>
          </div>

          {/* 4-segment thin linear bar */}
          <div className="grid grid-cols-4 gap-1" aria-hidden="true">
            {[1, 2, 3, 4].map((seg) => {
              const active = prediction && seg <= severityStyle.activeSegments;
              return (
                <div
                  key={seg}
                  className="h-1.5 rounded-full transition-colors duration-150"
                  style={{
                    backgroundColor: active ? severityStyle.segmentColor : "#E5E7EB",
                  }}
                />
              );
            })}
          </div>

          <p className="text-[12px] text-[#6B7280]">
            {prediction
              ? severityStyle.recommendation
              : "Load a road image to calculate severity score."}
          </p>
        </div>

        {/* 2. Detections list */}
        <div className="flex-1 min-h-[140px] flex flex-col overflow-hidden">
          <div className="px-4 pt-3.5 pb-2 shrink-0 flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#4B5563]">
              Detections
            </span>
            <span className="font-mono tabular-nums text-[11px] px-1.5 py-0.5 rounded bg-[#F1F3F5] text-[#4B5563]">
              {filteredDetections.length}
            </span>
          </div>

          {filteredDetections.length === 0 ? (
            <div className="flex-1 px-4 pb-4 flex items-center justify-center text-center">
              <p className="text-[12px] text-[#6B7280] max-w-[240px]">
                {prediction
                  ? `No defects above ${confThreshold.toFixed(2)} threshold. Lower the slider to inspect weaker candidates.`
                  : "Detected bounding boxes will be listed here."}
              </p>
            </div>
          ) : (
            <ul className="flex-1 overflow-y-auto divide-y divide-[#F3F4F6]">
              {filteredDetections.map((det, idx) => {
                const style = getLightDefectStyle(det.class_id, det.class_name);
                const isActive = activeIndex === idx;
                return (
                  <li key={`${det.class_id}-${idx}-${det.bbox_xyxy.join(",")}`}>
                    <button
                      type="button"
                      onMouseEnter={() => setHoveredIndex(idx)}
                      onMouseLeave={() => setHoveredIndex(null)}
                      onClick={() =>
                        setSelectedIndex((prev) => (prev === idx ? null : idx))
                      }
                      className={`w-full px-4 py-2.5 flex items-center justify-between gap-3 text-left transition-colors cursor-pointer ${
                        isActive ? "bg-[#F1F3F5]" : "hover:bg-[#F9FAFB]"
                      }`}
                    >
                      <span className="flex items-center gap-2.5 min-w-0">
                        <span
                          className="w-2 h-2 rounded-[2px] shrink-0"
                          style={{ backgroundColor: style.hex }}
                        />
                        <span className="text-[13px] font-medium text-[#111827] truncate">
                          {det.class_name}
                        </span>
                      </span>
                      <span className="flex items-center gap-3 shrink-0 font-mono tabular-nums text-[12px]">
                        <span className="text-[#111827] font-medium">
                          {(det.confidence * 100).toFixed(0)}%
                        </span>
                        <span className="text-[#6B7280] w-[42px] text-right">
                          {(det.area_ratio * 100).toFixed(1)}%
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* 3. Class summary */}
        <div className="p-4 shrink-0 space-y-2.5">
          <span className="block text-[12px] font-medium text-[#4B5563]">
            Class summary
          </span>
          <div className="grid grid-cols-2 gap-x-5 gap-y-2">
            {LIGHT_DEFECT_CLASSES.map((cls) => {
              const count = classCounts.get(cls.id) ?? 0;
              return (
                <div
                  key={cls.id}
                  className="flex items-center justify-between gap-2 text-[12px]"
                >
                  <span className="inline-flex items-center gap-2 text-[#4B5563] min-w-0">
                    <span
                      className="w-[6px] h-[6px] rounded-full shrink-0"
                      style={{ backgroundColor: cls.hex }}
                    />
                    <span className="truncate">{cls.shortLabel}</span>
                  </span>
                  <span
                    className={`font-mono tabular-nums ${
                      count > 0 ? "text-[#111827] font-medium" : "text-[#9CA3AF]"
                    }`}
                  >
                    {count}
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        {/* 4. Telemetry & Location */}
        <div className="p-4 shrink-0 space-y-2.5">
          <span className="block text-[12px] font-medium text-[#4B5563]">
            Telemetry &amp; location
          </span>

          <div className="space-y-1.5 text-[12px]">
            <div className="flex items-center justify-between">
              <span className="text-[#6B7280]">Preprocess</span>
              <span className="font-mono tabular-nums text-[#111827]">
                {prediction ? `${prediction.preprocess_ms.toFixed(1)} ms` : "—"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#6B7280]">ONNX inference</span>
              <span className="font-mono tabular-nums text-[#111827]">
                {prediction ? `${prediction.inference_ms.toFixed(1)} ms` : "—"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#6B7280]">Postprocess</span>
              <span className="font-mono tabular-nums text-[#111827]">
                {prediction ? `${prediction.postprocess_ms.toFixed(1)} ms` : "—"}
              </span>
            </div>
            <div className="flex items-center justify-between font-medium">
              <span className="text-[#111827]">Total latency</span>
              <span className="font-mono tabular-nums text-[#111827]">
                {prediction ? `${prediction.total_ms.toFixed(1)} ms` : "—"}
              </span>
            </div>
          </div>

          <div className="pt-2.5 border-t border-[#E5E7EB] flex items-center justify-between gap-2 text-[12px]">
            <span className="inline-flex items-center gap-1.5 text-[#6B7280] shrink-0">
              <MapPin className="w-[14px] h-[14px]" strokeWidth={1.6} />
              EXIF GPS
            </span>
            {prediction?.exif_gps ? (
              <span className="font-mono tabular-nums text-[#047857] text-right truncate">
                {prediction.exif_gps.lat.toFixed(5)},{" "}
                {prediction.exif_gps.lng.toFixed(5)}
              </span>
            ) : (
              <span className="text-[#6B7280] text-right">
                Not embedded · Phase 2 pin
              </span>
            )}
          </div>
        </div>

        {/* 5. Sticky bottom footer hook */}
        <div className="p-3.5 shrink-0 bg-[#FAFAFA]">
          {/* Phase 2 hook: wire onClick to POST /reports with image, detections, severity, and pin fallback */}
          <button
            type="button"
            disabled
            title="Planned for Phase 2 — persist verified road reports to live map"
            className="w-full h-9 rounded-md border border-[#E5E7EB] bg-white text-[12px] font-medium text-[#9CA3AF] cursor-not-allowed"
          >
            Submit to live map · Phase 2
          </button>
        </div>
      </aside>
    </div>
  );
}
