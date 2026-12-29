const API_BASE = "http://127.0.0.1:8000";

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed with status ${response.status}`);
  }
  return data;
}

export function fetchAreas() {
  return requestJson("/areas");
}

export function fetchInsights() {
  return requestJson("/insights");
}

export function fetchMetrics() {
  return requestJson("/metrics");
}

export function checkPrice(payload) {
  return requestJson("/check-price", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function formatPrice(lakhs) {
  if (lakhs === null || lakhs === undefined || Number.isNaN(Number(lakhs))) {
    return "—";
  }
  const val = Number(lakhs);
  if (val >= 100) {
    const cr = (val / 100).toFixed(2);
    return `₹${cr} Cr (${val.toFixed(1)} L)`;
  }
  return `₹${val.toFixed(1)} L`;
}
