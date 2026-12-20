// Talking to the viewer's server (tribuna/server.py): the same API the page
// before phase 18 used, unchanged.

/** The JSON at `path` (e.g. "/api/poll?known=0"); throws when it fails. */
export async function get(path) {
  // "./api/..." from "/api/...": relative, so the page works wherever it is served.
  const response = await fetch(`.${path}`, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}
