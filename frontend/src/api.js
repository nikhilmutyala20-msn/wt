/** Sends upload, session, storage, and analysis requests from the frontend to the backend API. */

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the analysis backend. Start the backend API and try again.");
  }

  const text = await response.text();
  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(response.ok ? "The backend returned an invalid response." : text || "The backend request failed.");
  }

  if (!response.ok) {
    const error = new Error(data.detail || "The backend request failed.");
    error.status = response.status;
    throw error;
  }
  return data;
}

export async function createUploadSession(mode) {
  return request("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
}

export async function listAnalyses() {
  return request("/api/analyses", { cache: "no-store" });
}

export async function deleteAnalysis(analysisId) {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}`, {
    method: "DELETE",
  });
}

export async function getStorageSummary() {
  return request("/api/storage", { cache: "no-store" });
}

export async function cleanupStorage({ clearAnalyses = false } = {}) {
  return request("/api/storage/cleanup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clear_analyses: clearAnalyses }),
  });
}

export async function uploadVideo(file, { mode, sessionId }) {
  const query = new URLSearchParams({
    filename: file.name,
    mode,
    session_id: sessionId,
  });
  return request(`/api/uploads?${query}`, {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream" },
    body: file,
  });
}

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

export async function startAnalysis({ mode, session_id, upload_ids, onProgress }) {
  const { analysis_id, status_url: statusUrl } = await request("/api/analysis", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, session_id, upload_ids }),
  });

  if (!analysis_id || !statusUrl) {
    throw new Error("The backend did not return an analysis job.");
  }

  while (true) {
    const job = await request(statusUrl, { cache: "no-store" });
    if (typeof job.progress === "number") {
      onProgress?.(job.progress, job.message || job.stage || "Analyzing");
    }

    if (job.status === "complete" && job.result) return job.result;
    if (job.status === "failed") {
      throw new Error(job.error?.detail || job.message || "Analysis failed.");
    }
    if (job.status !== "queued" && job.status !== "running") {
      throw new Error("The backend returned an unknown analysis status.");
    }
    await wait(1000);
  }
}
