const BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, { method = "GET", body } = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      credentials: "same-origin", // the admin session cookie
    });
  } catch {
    throw new ApiError("Could not reach the server. Check that the backend is running.", 0);
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new ApiError(typeof data?.detail === "string" ? data.detail : "Something went wrong. Try again.", res.status);
  }
  return data;
}

export async function getModelInfo() {
  const res = await fetch(`${BASE}/api/model`);
  if (!res.ok) throw new Error("The server did not answer.");
  return res.json();
}

/**
 * Upload an image for analysis. Uses XMLHttpRequest because fetch cannot report upload progress.
 * Returns { promise, abort }. No login is needed.
 */
export function predictImage(file, onProgress) {
  const xhr = new XMLHttpRequest();
  const promise = new Promise((resolve, reject) => {
    xhr.open("POST", `${BASE}/api/analysis/predict`);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve(xhr.response);
      const detail = xhr.response?.detail;
      reject(new Error(typeof detail === "string" ? detail : "The analysis failed. Try again."));
    };
    xhr.onerror = () => reject(new Error("Could not reach the server. Check that the backend is running."));
    xhr.onabort = () => reject(Object.assign(new Error("Cancelled"), { cancelled: true }));
    const body = new FormData();
    body.append("file", file);
    xhr.send(body);
  });
  return { promise, abort: () => xhr.abort() };
}

/** Administrator endpoints. Each one answers 401 (ApiError.status) when the session has ended. */
export const admin = {
  me: () => request("/api/auth/me"),
  login: (username, password) => request("/api/auth/login", { method: "POST", body: { username, password } }),
  logout: () => request("/api/auth/logout", { method: "POST" }),
  overview: () => request("/api/dashboard/overview"),
  // The offset lets the server group days by the viewer's local calendar day.
  predictions: () => request(`/api/dashboard/predictions?tz_offset_min=${-new Date().getTimezoneOffset()}`),
  performance: () => request("/api/dashboard/performance"),
  system: () => request("/api/dashboard/system"),
  history: (params) => request(`/api/analysis/history?${new URLSearchParams(params)}`),
  remove: (id) => request(`/api/analysis/${id}`, { method: "DELETE" }),
  imageUrl: (id) => `${BASE}/api/analysis/${id}/image`,
};
