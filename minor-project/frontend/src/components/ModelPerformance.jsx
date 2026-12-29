import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function ModelPerformance({ metrics, loading, error }) {
  if (loading) return <div className="card loading-box">Loading model performance...</div>;
  if (error) return <div className="error-box">{error}</div>;
  if (!metrics) return null;

  return (
    <div>
      <div className="kpi-grid">
        <div className="kpi-box">
          <div className="kpi-label">Selected Model</div>
          <div className="kpi-value" style={{ fontSize: "1.05rem" }}>
            {metrics.best_model}
          </div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Test MAE</div>
          <div className="kpi-value">{metrics.best_test_metrics.mae} L</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Test RMSE</div>
          <div className="kpi-value">{metrics.best_test_metrics.rmse} L</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Test R²</div>
          <div className="kpi-value">{metrics.best_test_metrics.r2}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Test Range Coverage</div>
          <div className="kpi-value">{metrics.test_range_coverage_pct}%</div>
        </div>
      </div>

      <div className="card">
        <h3>Cross-Validation vs. Test Error (MAE &amp; RMSE in Lakhs)</h3>
        <div className="chart-box">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metrics.model_comparison}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" tick={{ fontSize: 11 }} />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="cv_mae" name="CV MAE (L)" fill="#3b82f6" />
              <Bar dataKey="test_mae" name="Test MAE (L)" fill="#1d4ed8" />
              <Bar dataKey="cv_rmse" name="CV RMSE (L)" fill="#f59e0b" />
              <Bar dataKey="test_rmse" name="Test RMSE (L)" fill="#d97706" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <h3>All Candidate Models (5-Fold CV &amp; 20% Test Split)</h3>
        <p style={{ color: "var(--muted)", fontSize: "0.9rem" }}>
          Fairness range uses the 10th to 90th percentile of CV training errors:{" "}
          <strong>
            [{metrics.err_p10_lakhs} L, +{metrics.err_p90_lakhs} L]
          </strong>
          . On the held-out test set ({metrics.test_rows} rows),{" "}
          <strong>{metrics.test_range_coverage_pct}%</strong> of actual prices fell inside this band.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>CV MAE (L)</th>
                <th>CV RMSE (L)</th>
                <th>CV R²</th>
                <th>Test MAE (L)</th>
                <th>Test RMSE (L)</th>
                <th>Test R²</th>
              </tr>
            </thead>
            <tbody>
              {metrics.model_comparison.map((row) => (
                <tr
                  key={row.model}
                  style={
                    row.model === metrics.best_model
                      ? { background: "#eff6ff", fontWeight: 600 }
                      : undefined
                  }
                >
                  <td>{row.model}</td>
                  <td>{row.cv_mae}</td>
                  <td>{row.cv_rmse}</td>
                  <td>{row.cv_r2}</td>
                  <td>{row.test_mae}</td>
                  <td>{row.test_rmse}</td>
                  <td>{row.test_r2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
