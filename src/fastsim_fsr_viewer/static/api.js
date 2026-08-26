"use strict";

export const token =
  new URLSearchParams(location.hash.slice(1)).get("token") || "";

export async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-FSR-Viewer-Token", token);
  const response = await fetch(path, {
    ...options,
    headers,
    cache: options.cache || "no-store",
  });
  if (!response.ok) {
    let message = `${response.status}`;
    try {
      message = (await response.json()).error.message;
    } catch (_) {}
    throw new Error(message);
  }
  return response;
}

export const getJSON = (path) => api(path).then((response) => response.json());
