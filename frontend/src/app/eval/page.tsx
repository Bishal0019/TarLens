import type { Metadata } from "next";
import { EvalClient } from "@/components/EvalClient";

export const metadata: Metadata = {
  title: "Model evaluation — TarLens",
  description:
    "YOLO11s trained on RDD2022 street-level splits with per-country generalization slices, ONNX Runtime CPU benchmarks, confusion matrix, and failure audit.",
};

export default function EvalPage() {
  return <EvalClient />;
}
