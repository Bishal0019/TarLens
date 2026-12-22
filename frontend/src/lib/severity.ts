import type { Detection, SeverityLevel } from "@/types/tarlens";

/**
 * Exact 1:1 port of backend/app/severity.py
 */
export const CLASS_DANGER_WEIGHTS: Record<string, number> = {
  Pothole: 1.0,
  "Alligator Crack": 0.85,
  "Transverse Crack": 0.45,
  "Longitudinal Crack": 0.4,
};

export const CLASS_ID_DANGER_WEIGHTS: Record<number, number> = {
  0: 0.4, // Longitudinal Crack
  1: 0.45, // Transverse Crack
  2: 0.85, // Alligator Crack
  3: 1.0, // Pothole
};

export interface DamageClassMeta {
  id: number;
  name: string;
  shortLabel: string;
  color: string;
  bgTint: string;
  borderTint: string;
  textClass: string;
  pillBgClass: string;
  pillBorderClass: string;
}

export const DAMAGE_CLASSES: DamageClassMeta[] = [
  {
    id: 3,
    name: "Pothole",
    shortLabel: "Pothole",
    color: "#ef4444",
    bgTint: "rgba(239, 68, 68, 0.16)",
    borderTint: "rgba(239, 68, 68, 0.45)",
    textClass: "text-red-400",
    pillBgClass: "bg-red-500/12",
    pillBorderClass: "border-red-500/30",
  },
  {
    id: 2,
    name: "Alligator Crack",
    shortLabel: "Alligator",
    color: "#f97316",
    bgTint: "rgba(249, 115, 22, 0.16)",
    borderTint: "rgba(249, 115, 22, 0.45)",
    textClass: "text-orange-400",
    pillBgClass: "bg-orange-500/12",
    pillBorderClass: "border-orange-500/30",
  },
  {
    id: 1,
    name: "Transverse Crack",
    shortLabel: "Transverse",
    color: "#eab308",
    bgTint: "rgba(234, 179, 8, 0.16)",
    borderTint: "rgba(234, 179, 8, 0.45)",
    textClass: "text-amber-400",
    pillBgClass: "bg-amber-500/12",
    pillBorderClass: "border-amber-500/30",
  },
  {
    id: 0,
    name: "Longitudinal Crack",
    shortLabel: "Longitudinal",
    color: "#38bdf8",
    bgTint: "rgba(56, 189, 248, 0.16)",
    borderTint: "rgba(56, 189, 248, 0.45)",
    textClass: "text-sky-400",
    pillBgClass: "bg-sky-500/12",
    pillBorderClass: "border-sky-500/30",
  },
];

const CLASS_META_BY_ID = new Map<number, DamageClassMeta>(
  DAMAGE_CLASSES.map((meta) => [meta.id, meta])
);

const CLASS_META_BY_NAME = new Map<string, DamageClassMeta>(
  DAMAGE_CLASSES.map((meta) => [meta.name, meta])
);

export function getClassMeta(classId: number, className?: string): DamageClassMeta {
  if (className) {
    const byName = CLASS_META_BY_NAME.get(className);
    if (byName) return byName;
  }
  return (
    CLASS_META_BY_ID.get(classId) ?? {
      id: classId,
      name: className ?? `Class ${classId}`,
      shortLabel: className ?? `C${classId}`,
      color: "#94a3b8",
      bgTint: "rgba(148, 163, 184, 0.16)",
      borderTint: "rgba(148, 163, 184, 0.45)",
      textClass: "text-slate-300",
      pillBgClass: "bg-slate-500/12",
      pillBorderClass: "border-slate-500/30",
    }
  );
}

/**
 * Deterministic 0-100 severity score matching backend/app/severity.py 1:1.
 */
export function computeSeverity(
  detections: Pick<Detection, "class_id" | "class_name" | "confidence" | "area_ratio">[]
): { score: number; level: SeverityLevel } {
  if (!detections.length) {
    return { score: 0.0, level: "Low" };
  }

  let weightedSum = 0.0;
  let maxSingle = 0.0;

  for (const det of detections) {
    const weight =
      CLASS_DANGER_WEIGHTS[det.class_name] ??
      CLASS_ID_DANGER_WEIGHTS[det.class_id] ??
      0.4;

    const conf = Math.max(0.0, Math.min(1.0, Number(det.confidence) || 0.0));
    const areaRatio = Math.max(0.0, Math.min(1.0, Number(det.area_ratio) || 0.0));

    // Area factor ranges smoothly from 0.40 (tiny) to 1.00 (area_ratio >= ~0.16)
    const areaFactor = 0.4 + 0.6 * Math.min(1.0, Math.sqrt(areaRatio) * 2.5);
    const contribution = weight * conf * areaFactor;

    weightedSum += contribution;
    if (contribution > maxSingle) {
      maxSingle = contribution;
    }
  }

  // Count bonus gently rewards dense multi-defect road frames
  const count = detections.length;
  const countMultiplier = 1.0 + 0.05 * Math.min(10, Math.max(0, count - 1));

  // Saturating curve mapped to [0, 100]
  const effectiveDamage = (0.75 * weightedSum + 0.25 * maxSingle) * countMultiplier;
  const rawScore = 100.0 * (1.0 - Math.exp(-0.95 * effectiveDamage));
  const clamped = Math.max(0.0, Math.min(100.0, rawScore));
  const score = Math.round(clamped * 100) / 100;

  let level: SeverityLevel;
  if (score < 25.0) {
    level = "Low";
  } else if (score < 50.0) {
    level = "Medium";
  } else if (score < 75.0) {
    level = "High";
  } else {
    level = "Critical";
  }

  return { score, level };
}

export function getSeverityMeta(level: SeverityLevel): {
  barColor: string;
  badgeClass: string;
  textClass: string;
  description: string;
} {
  switch (level) {
    case "Critical":
      return {
        barColor: "bg-red-500",
        badgeClass: "bg-red-500/15 text-red-300 border-red-500/35",
        textClass: "text-red-400",
        description: "Immediate maintenance dispatch recommended",
      };
    case "High":
      return {
        barColor: "bg-orange-500",
        badgeClass: "bg-orange-500/15 text-orange-300 border-orange-500/35",
        textClass: "text-orange-400",
        description: "Priority resurfacing / patching queue",
      };
    case "Medium":
      return {
        barColor: "bg-amber-400",
        badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/35",
        textClass: "text-amber-400",
        description: "Monitor & schedule routine inspection",
      };
    case "Low":
    default:
      return {
        barColor: "bg-emerald-400",
        badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
        textClass: "text-emerald-400",
        description: "Minimal or no significant road defects",
      };
  }
}
