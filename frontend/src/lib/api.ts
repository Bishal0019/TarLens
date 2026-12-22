import type { HealthResponse, PredictResponse } from "@/types/tarlens";

const RAW_API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
export const API_BASE_URL = RAW_API_URL.replace(/\/+$/, "");

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function checkHealth(timeoutMs = 7000): Promise<HealthResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal: controller.signal,
      cache: "no-store",
    });

    if (!res.ok) {
      throw new ApiError(
        `Health check returned HTTP ${res.status}.`,
        res.status
      );
    }

    return (await res.json()) as HealthResponse;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(
        "Backend health check timed out. If deployed on Render free tier, the instance may be waking up."
      );
    }
    throw new ApiError(
      `Cannot reach TarLens API at ${API_BASE_URL}. Confirm the FastAPI server is running.`
    );
  } finally {
    clearTimeout(timer);
  }
}

export async function predictRoadDamage(
  file: File,
  conf = 0.15,
  iou = 0.45,
  timeoutMs = 60000
): Promise<PredictResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const formData = new FormData();
  formData.append("file", file, file.name);

  const params = new URLSearchParams({
    conf: conf.toFixed(2),
    iou: iou.toFixed(2),
  });

  try {
    const res = await fetch(`${API_BASE_URL}/predict?${params.toString()}`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    if (!res.ok) {
      let detail = `Inference request failed (HTTP ${res.status}).`;
      try {
        const body = (await res.json()) as { detail?: string };
        if (typeof body?.detail === "string" && body.detail.trim()) {
          detail = body.detail;
        }
      } catch {
        // Ignore JSON parse errors on non-JSON error responses
      }
      throw new ApiError(detail, res.status);
    }

    return (await res.json()) as PredictResponse;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(
        "Request timed out after 60s. If the backend is cold-starting on free hosting, retry in a few seconds."
      );
    }
    throw new ApiError(
      `Backend offline or unreachable at ${API_BASE_URL}. Start FastAPI on port 8000 (or check NEXT_PUBLIC_API_URL).`
    );
  } finally {
    clearTimeout(timer);
  }
}
