import React from "react";
import { formatPrice } from "../api.js";

function getBadgeClass(result) {
  if (result.low_confidence) return "badge badge-low";
  if (result.verdict === "Within range") return "badge badge-within";
  if (result.verdict === "Below range") return "badge badge-below";
  return "badge badge-above";
}

export default function ResultCard({ result }) {
  if (!result) {
    return (
      <div className="card">
        <h2>Fairness Result</h2>
        <p style={{ color: "var(--muted)" }}>
          Enter property details and click <strong>Check Asking Price</strong> to see
          the model estimate, 10th–90th percentile fairness band, and coefficient breakdown.
        </p>
      </div>
    );
  }

  const minScale = Math.max(
    0,
    Math.min(result.range_low_lakhs, result.asking_price_lakhs) * 0.85
  );
  const maxScale = Math.max(
    result.range_high_lakhs,
    result.asking_price_lakhs,
    minScale + 1
  ) * 1.1;
  const span = maxScale - minScale;

  const toPct = (val) =>
    Math.min(100, Math.max(0, ((val - minScale) / span) * 100));

  const bandLeft = toPct(result.range_low_lakhs);
  const bandWidth = Math.max(2, toPct(result.range_high_lakhs) - bandLeft);
  const predPos = toPct(result.predicted_price_lakhs);
  const askPos = toPct(result.asking_price_lakhs);

  return (
    <div className="card">
      <div className="verdict-row">
        <h2 style={{ margin: 0 }}>Fairness Result</h2>
        <span className={getBadgeClass(result)}>
          {result.low_confidence ? "Low confidence — No verdict" : result.verdict}
        </span>
      </div>

      <p style={{ marginTop: 4, color: "var(--muted)", fontSize: "0.9rem" }}>
        {result.confidence_note}
      </p>

      <div className="kpi-grid" style={{ marginTop: 14 }}>
        <div className="kpi-box">
          <div className="kpi-label">Asking Price</div>
          <div className="kpi-value">{formatPrice(result.asking_price_lakhs)}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Predicted Price</div>
          <div className="kpi-value">{formatPrice(result.predicted_price_lakhs)}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Fair Range (10th–90th)</div>
          <div className="kpi-value" style={{ fontSize: "1.05rem" }}>
            {formatPrice(result.range_low_lakhs)} – {formatPrice(result.range_high_lakhs)}
          </div>
        </div>
      </div>

      <div className="range-visual">
        <div style={{ fontSize: "0.85rem", fontWeight: 600 }}>
          Asking vs. Calibrated Range (Blue band = 10th–90th pct error band, Dark line = Predicted, Red line = Asking)
        </div>
        <div className="range-track">
          <div
            className="range-band"
            style={{ left: `${bandLeft}%`, width: `${bandWidth}%` }}
          />
          <div
            className="range-marker marker-pred"
            style={{ left: `${predPos}%` }}
            title={`Predicted: ${formatPrice(result.predicted_price_lakhs)}`}
          />
          <div
            className="range-marker marker-ask"
            style={{ left: `${askPos}%` }}
            title={`Asking: ${formatPrice(result.asking_price_lakhs)}`}
          />
        </div>
        <div className="range-labels">
          <span>Low: {formatPrice(result.range_low_lakhs)}</span>
          <span>
            Diff: {result.difference_lakhs >= 0 ? "+" : ""}
            {result.difference_lakhs.toFixed(1)} L ({result.difference_pct >= 0 ? "+" : ""}
            {result.difference_pct.toFixed(1)}%)
          </span>
          <span>High: {formatPrice(result.range_high_lakhs)}</span>
        </div>
      </div>

      <h3>How the Model Reached This Estimate</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Factor</th>
              <th>Input</th>
              <th>Coefficient</th>
              <th>Effect</th>
            </tr>
          </thead>
          <tbody>
            {result.explanations.map((exp) => (
              <tr key={exp.factor}>
                <td><strong>{exp.factor}</strong></td>
                <td>{exp.input_value}</td>
                <td>{exp.coefficient}</td>
                <td>{exp.effect_description}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
