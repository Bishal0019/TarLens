import type { SeverityLevel } from "@/types/tarlens";

export interface LightDefectStyle {
  id: number;
  name: string;
  shortLabel: string;
  hex: string;
  softBg: string;
  border: string;
}

/**
 * Light-theme semantic road defect palette (high legibility on both white UI and outdoor asphalt).
 * Keeps src/lib/severity.ts math untouched.
 */
export const LIGHT_DEFECT_CLASSES: LightDefectStyle[] = [
  {
    id: 3,
    name: "Pothole",
    shortLabel: "Pothole",
    hex: "#DC2626",
    softBg: "#FEF2F2",
    border: "#FECACA",
  },
  {
    id: 2,
    name: "Alligator Crack",
    shortLabel: "Alligator",
    hex: "#EA580C",
    softBg: "#FFF7ED",
    border: "#FED7AA",
  },
  {
    id: 1,
    name: "Transverse Crack",
    shortLabel: "Transverse",
    hex: "#CA8A04",
    softBg: "#FEFCE8",
    border: "#FEF08A",
  },
  {
    id: 0,
    name: "Longitudinal Crack",
    shortLabel: "Longitudinal",
    hex: "#0284C7",
    softBg: "#F0F9FF",
    border: "#BAE6FD",
  },
];

const BY_ID = new Map(LIGHT_DEFECT_CLASSES.map((c) => [c.id, c]));
const BY_NAME = new Map(LIGHT_DEFECT_CLASSES.map((c) => [c.name, c]));

export function getLightDefectStyle(classId: number, className?: string): LightDefectStyle {
  if (className) {
    const byName = BY_NAME.get(className);
    if (byName) return byName;
  }
  return (
    BY_ID.get(classId) ?? {
      id: classId,
      name: className ?? `Class ${classId}`,
      shortLabel: className ?? `Class ${classId}`,
      hex: "#4B5563",
      softBg: "#F3F4F6",
      border: "#E5E7EB",
    }
  );
}

export function getLightSeverityStyle(level: SeverityLevel): {
  label: SeverityLevel;
  badgeBg: string;
  badgeText: string;
  badgeBorder: string;
  segmentColor: string;
  activeSegments: number;
  recommendation: string;
} {
  switch (level) {
    case "Critical":
      return {
        label: "Critical",
        badgeBg: "#FEF2F2",
        badgeText: "#DC2626",
        badgeBorder: "#FECACA",
        segmentColor: "#DC2626",
        activeSegments: 4,
        recommendation: "Dispatch immediate repair crew.",
      };
    case "High":
      return {
        label: "High",
        badgeBg: "#FFF7ED",
        badgeText: "#EA580C",
        badgeBorder: "#FED7AA",
        segmentColor: "#EA580C",
        activeSegments: 3,
        recommendation: "Prioritize patching or resurfacing.",
      };
    case "Medium":
      return {
        label: "Medium",
        badgeBg: "#FEFCE8",
        badgeText: "#A16207",
        badgeBorder: "#FEF08A",
        segmentColor: "#CA8A04",
        activeSegments: 2,
        recommendation: "Monitor during routine inspection.",
      };
    case "Low":
    default:
      return {
        label: "Low",
        badgeBg: "#ECFDF5",
        badgeText: "#047857",
        badgeBorder: "#A7F3D0",
        segmentColor: "#059669",
        activeSegments: 1,
        recommendation: "No urgent structural defects detected.",
      };
  }
}
