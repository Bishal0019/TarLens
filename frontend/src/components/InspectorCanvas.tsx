"use client";

import { useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { getLightDefectStyle } from "@/lib/defectStyles";
import type { Detection } from "@/types/tarlens";

export interface InspectorCanvasHandle {
  downloadAnnotatedPng: (filename?: string) => void;
}

interface InspectorCanvasProps {
  imageUrl: string;
  apiWidth?: number;
  apiHeight?: number;
  detections: Detection[];
  showBoxes: boolean;
  activeIndex: number | null;
  onHoverChange?: (index: number | null) => void;
  onSelectChange?: (index: number | null) => void;
  ref?: React.Ref<InspectorCanvasHandle>;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function renderDetectionsOnContext(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  renderW: number,
  renderH: number,
  apiWidth: number,
  apiHeight: number,
  detections: Detection[],
  showBoxes: boolean,
  activeIndex: number | null,
  scaleFactor: number
) {
  ctx.clearRect(0, 0, renderW, renderH);
  ctx.drawImage(img, 0, 0, renderW, renderH);

  if (!showBoxes || !detections.length) return;

  const scaleX = renderW / Math.max(1, apiWidth);
  const scaleY = renderH / Math.max(1, apiHeight);
  const hasActive =
    activeIndex !== null && activeIndex >= 0 && activeIndex < detections.length;

  const drawSingle = (det: Detection, isHighlighted: boolean) => {
    const style = getLightDefectStyle(det.class_id, det.class_name);
    const [rawX1, rawY1, rawX2, rawY2] = det.bbox_xyxy;
    const x1 = rawX1 * scaleX;
    const y1 = rawY1 * scaleY;
    const x2 = rawX2 * scaleX;
    const y2 = rawY2 * scaleY;
    const bw = Math.max(1, x2 - x1);
    const bh = Math.max(1, y2 - y1);

    ctx.save();
    ctx.globalAlpha = hasActive && !isHighlighted ? 0.3 : 1;

    // 0% fill normally so asphalt texture stays legible; 12% tint only on active/hovered box
    if (isHighlighted) {
      ctx.fillStyle = `${style.hex}1F`;
      ctx.fillRect(x1, y1, bw, bh);
    }

    const strokeW = (isHighlighted ? 2.5 : 2) * scaleFactor;
    ctx.strokeStyle = style.hex;
    ctx.lineWidth = strokeW;
    ctx.strokeRect(x1, y1, bw, bh);

    // Crisp compact label flag ("Pothole · 42%")
    const pct = Math.round(det.confidence * 100);
    const labelText = `${style.shortLabel} · ${pct}%`;
    const fontSize = Math.max(11, Math.round(11 * scaleFactor));
    ctx.font = `500 ${fontSize}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
    const metrics = ctx.measureText(labelText);
    const padX = Math.round(5 * scaleFactor);
    const flagH = Math.round(18 * scaleFactor);
    const flagW = Math.ceil(metrics.width + padX * 2);

    let flagX = Math.max(0, x1 - strokeW / 2);
    if (flagX + flagW > renderW) {
      flagX = Math.max(0, renderW - flagW);
    }

    // Place label inside top-left if y1 < 22px (scaled) so it never clips off top edge
    const topThreshold = 22 * scaleFactor;
    const flagY = y1 < topThreshold ? y1 + strokeW / 2 : y1 - flagH - strokeW / 2;

    drawRoundedRect(ctx, flagX, Math.max(0, flagY), flagW, flagH, 2 * scaleFactor);
    ctx.fillStyle = style.hex;
    ctx.fill();

    ctx.fillStyle = "#FFFFFF";
    ctx.textBaseline = "middle";
    ctx.fillText(labelText, flagX + padX, Math.max(0, flagY) + flagH / 2 + 0.5);

    ctx.restore();
  };

  for (let i = 0; i < detections.length; i++) {
    if (i === activeIndex) continue;
    drawSingle(detections[i], false);
  }
  if (hasActive && activeIndex !== null) {
    drawSingle(detections[activeIndex], true);
  }
}

export function InspectorCanvas({
  imageUrl,
  apiWidth,
  apiHeight,
  detections,
  showBoxes,
  activeIndex,
  onHoverChange,
  onSelectChange,
  ref,
}: InspectorCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [imgMeta, setImgMeta] = useState<{ w: number; h: number } | null>(null);
  const [bounds, setBounds] = useState<{ w: number; h: number }>({ w: 0, h: 0 });

  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      imgRef.current = img;
      setImgMeta({ w: img.naturalWidth, h: img.naturalHeight });
    };
    img.src = imageUrl;
    return () => {
      cancelled = true;
    };
  }, [imageUrl]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      setBounds({
        w: Math.max(0, Math.floor(el.clientWidth)),
        h: Math.max(0, Math.floor(el.clientHeight)),
      });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !imgMeta || bounds.w <= 0) return;

    const maxH = bounds.h > 120 ? bounds.h : Math.round(bounds.w * 0.72);
    const aspect = imgMeta.w / Math.max(1, imgMeta.h);

    let displayW = bounds.w;
    let displayH = displayW / aspect;
    if (displayH > maxH) {
      displayH = maxH;
      displayW = displayH * aspect;
    }

    displayW = Math.max(1, Math.floor(displayW));
    displayH = Math.max(1, Math.floor(displayH));

    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    canvas.style.width = `${displayW}px`;
    canvas.style.height = `${displayH}px`;
    canvas.width = Math.round(displayW * dpr);
    canvas.height = Math.round(displayH * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    renderDetectionsOnContext(
      ctx,
      img,
      displayW,
      displayH,
      apiWidth || imgMeta.w,
      apiHeight || imgMeta.h,
      detections,
      showBoxes,
      activeIndex,
      1
    );
  }, [activeIndex, apiHeight, apiWidth, bounds.h, bounds.w, detections, imgMeta, showBoxes]);

  useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  useImperativeHandle(
    ref,
    () => ({
      downloadAnnotatedPng: (filename = "tarlens-annotated.png") => {
        const img = imgRef.current;
        if (!img || !imgMeta) return;
        const offscreen = document.createElement("canvas");
        offscreen.width = imgMeta.w;
        offscreen.height = imgMeta.h;
        const ctx = offscreen.getContext("2d");
        if (!ctx) return;

        const scaleFactor = Math.max(0.95, Math.min(3.0, imgMeta.w / 900));
        renderDetectionsOnContext(
          ctx,
          img,
          imgMeta.w,
          imgMeta.h,
          apiWidth || imgMeta.w,
          apiHeight || imgMeta.h,
          detections,
          true,
          null,
          scaleFactor
        );

        const link = document.createElement("a");
        link.download = filename;
        link.href = offscreen.toDataURL("image/png");
        link.click();
      },
    }),
    [apiHeight, apiWidth, detections, imgMeta]
  );

  const hitTestIndex = (e: React.MouseEvent<HTMLCanvasElement>): number | null => {
    if (!showBoxes || !detections.length || !canvasRef.current || !imgMeta) {
      return null;
    }
    const rect = canvasRef.current.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const sx = rect.width / Math.max(1, apiWidth || imgMeta.w);
    const sy = rect.height / Math.max(1, apiHeight || imgMeta.h);

    let bestIdx: number | null = null;
    let bestArea = Number.POSITIVE_INFINITY;
    for (let i = 0; i < detections.length; i++) {
      const [x1, y1, x2, y2] = detections[i].bbox_xyxy;
      const bx1 = x1 * sx;
      const by1 = y1 * sy;
      const bx2 = x2 * sx;
      const by2 = y2 * sy;
      if (px >= bx1 && px <= bx2 && py >= by1 && py <= by2) {
        const area = (bx2 - bx1) * (by2 - by1);
        if (area < bestArea) {
          bestArea = area;
          bestIdx = i;
        }
      }
    }
    return bestIdx;
  };

  return (
    <div
      ref={containerRef}
      className="w-full h-full flex items-center justify-center min-h-[280px]"
    >
      <canvas
        ref={canvasRef}
        onPointerMove={(e) => onHoverChange?.(hitTestIndex(e))}
        onPointerLeave={() => onHoverChange?.(null)}
        onClick={(e) => {
          const hit = hitTestIndex(e);
          onSelectChange?.(hit);
        }}
        className="block max-w-full max-h-full cursor-crosshair bg-white"
        style={{
          outline: "1px solid rgba(17, 24, 39, 0.12)",
          boxShadow: "0 1px 2px rgba(16, 24, 40, 0.05)",
        }}
        aria-label="Road damage detection canvas"
      />
    </div>
  );
}
