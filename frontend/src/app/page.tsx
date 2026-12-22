import fs from "node:fs";
import path from "node:path";
import { InspectorClient } from "@/components/InspectorClient";
import type { SampleImage } from "@/types/tarlens";

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);

function discoverSampleImages(): SampleImage[] {
  const samplesDir = path.join(process.cwd(), "public", "samples");
  try {
    const entries = fs.readdirSync(samplesDir, { withFileTypes: true });
    return entries
      .filter((entry) => {
        if (!entry.isFile()) return false;
        const ext = path.extname(entry.name).toLowerCase();
        return IMAGE_EXTENSIONS.has(ext);
      })
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((entry) => {
        const base = path.basename(entry.name, path.extname(entry.name));
        const label = base.replace(/[_-]+/g, " ").trim();
        return {
          name: entry.name,
          label: label || entry.name,
          url: `/samples/${encodeURIComponent(entry.name)}`,
        };
      });
  } catch {
    return [];
  }
}

export default function HomePage() {
  const samples = discoverSampleImages();
  return <InspectorClient samples={samples} />;
}
