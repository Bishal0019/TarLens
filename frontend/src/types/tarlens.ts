export type SeverityLevel = "Low" | "Medium" | "High" | "Critical";

export interface HealthResponse {
  status: string;
  model_path: string;
  input_name: string;
  input_shape: Array<number | string>;
  output_name: string;
  output_shape: Array<number | string>;
  providers: string[];
  classes: Record<string, string>;
}

export interface ExifGPS {
  lat: number;
  lng: number;
}

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  area_ratio: number;
}

export interface PredictResponse {
  image_width: number;
  image_height: number;
  preprocess_ms: number;
  inference_ms: number;
  postprocess_ms: number;
  total_ms: number;
  severity_score: number;
  severity_level: SeverityLevel;
  exif_gps: ExifGPS | null;
  detections: Detection[];
}

export interface SampleImage {
  name: string;
  label: string;
  url: string;
}

export interface MetricsOverall {
  precision: number;
  recall: number;
  f1: number;
  mAP50: number;
  mAP50_95: number;
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1?: number;
  mAP50: number;
  mAP50_95: number;
}

export interface CountryMetrics {
  images: number;
  precision: number;
  recall: number;
  mAP50: number;
  mAP50_95: number;
}

export interface FailureCase {
  filename: string;
  category: string;
  gt_count: number;
  pred_count: number;
  tp: number;
  fp: number;
  fn: number;
}

export interface ErrorAnalysis {
  total_tp: number;
  total_fp: number;
  total_fn: number;
  background_images_total: number;
  background_images_with_fp: number;
  background_fp_rate?: number;
  selected_failure_cases: FailureCase[];
}

export interface MetricsV1 {
  model_checkpoint: string;
  dataset_yaml: string;
  split: string;
  num_test_images: number;
  overall: MetricsOverall;
  per_class: Record<string, PerClassMetrics>;
  error_analysis_at_conf_0_25_iou_0_50: ErrorAnalysis;
}

export interface MetricsV2 {
  model_checkpoint: string;
  dataset_yaml: string;
  split: string;
  num_test_images: number;
  overall: MetricsOverall;
  per_class: Record<string, PerClassMetrics>;
  per_country: Record<string, CountryMetrics>;
  error_analysis_at_conf_0_25_iou_0_50: ErrorAnalysis;
}

export interface BenchmarkTiming {
  mean_ms: number;
  median_ms: number;
  p95_ms: number;
  min_ms: number;
  max_ms: number;
  fps_from_mean: number;
}

export interface BenchmarkData {
  device: string;
  ort_providers: string[];
  num_warmup: number;
  num_images: number;
  image_names_sample: string[];
  onnx_model: {
    onnx_path: string;
    file_size_mb: number;
    opset: number;
    dynamic: boolean;
    simplify: boolean;
    imgsz: number;
    inputs: Array<{ name: string; shape: number[]; type: string }>;
    outputs: Array<{ name: string; shape: number[]; type: string }>;
  };
  pytorch_cpu_end_to_end: BenchmarkTiming;
  onnxruntime_cpu_inference_only: BenchmarkTiming;
  onnxruntime_cpu_preprocess_plus_inference: BenchmarkTiming;
  speedup_ort_infer_vs_pytorch: number;
  speedup_ort_preproc_plus_infer_vs_pytorch: number;
  pt_file_size_mb: number;
}
