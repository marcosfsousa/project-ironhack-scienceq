import { useEffect, useState } from "react";

/**
 * Whether the server allows adding videos (GET /api/config).
 * Loading, an error or an unexpected response all count as off.
 */
export function useIngestEnabled(): boolean {
  const [enabled, setEnabled] = useState(false);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const res = await fetch("/api/config");
        if (!res.ok) return;
        const data = await res.json();
        if (alive) setEnabled(data?.ingest_enabled === true);
      } catch {
        // stay off
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  return enabled;
}
