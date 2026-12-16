// JSON calls to the server's endpoints. A failure carries the server's own message, which is shown as text.
export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export async function api(method, path, body) {
  let r;
  try {
    r = await fetch(path, { method, ...(body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  } catch { throw new ApiError(0, "could not reach the server"); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, data.error || "HTTP " + r.status);
  return data;
}

export const q = encodeURIComponent;
