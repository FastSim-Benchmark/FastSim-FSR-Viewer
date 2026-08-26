"use strict";

/** Local export-job client. The caller supplies the token-aware API transport. */
export async function createExportJob(api, request) {
  const response = await api("/api/v1/export-jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  return response.json();
}

export async function waitForExportJob(api, job, { onProgress, signal } = {}) {
  let current = job;
  while (current.status === "queued" || current.status === "running") {
    if (signal?.aborted) {
      await api(`/api/v1/export-jobs/${current.id}/cancel`, {
        method: "POST",
        body: "",
      });
      throw new DOMException("Export cancelled", "AbortError");
    }
    onProgress?.(current);
    await new Promise((resolve) => setTimeout(resolve, 250));
    current = await api(`/api/v1/export-jobs/${current.id}`).then((response) =>
      response.json(),
    );
  }
  onProgress?.(current);
  if (current.status !== "completed")
    throw new Error(current.error || current.detail);
  return current;
}
