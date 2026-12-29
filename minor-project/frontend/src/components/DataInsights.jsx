import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatPrice } from "../api.js";

export default function DataInsights({ insights, loading, error }) {
  if (loading) return <div className="card loading-box">Loading dataset insights...</div>;
  if (error) return <div className="error-box">{error}</div>;
  if (!insights) return null;

  const { summary, top_expensive_locations, bhk_distribution, price_bands, scatter_sample } =
    insights;

  return (
    <div>
      <div className="kpi-grid">
        <div className="kpi-box">
          <div className="kpi-label">Clean Listings</div>
          <div className="kpi-value">{summary.total_listings.toLocaleString()}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Unique Locations</div>
          <div className="kpi-value">{summary.unique_locations.toLocaleString()}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Median Price</div>
          <div className="kpi-value">{formatPrice(summary.median_price_lakhs)}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Median Sq Ft</div>
          <div className="kpi-value">{summary.median_sqft.toLocaleString()}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Median ₹ / Sq Ft</div>
          <div className="kpi-value">₹{summary.median_price_per_sqft.toLocaleString()}</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Top Expensive Areas (Median ₹/Sq Ft, min 20 listings)</h3>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={top_expensive_locations}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 40, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="location" width={120} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => `₹${Number(v).toLocaleString()}/sqft`} />
                <Bar dataKey="median_ppsf" fill="#1d4ed8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3>Price Distribution Across Listings</h3>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={price_bands}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="band" tick={{ fontSize: 11 }} />
                <YAxis />
                <Tooltip />
                <Bar dataKey="count" fill="#0f766e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Median Price by BHK (1–6 BHK)</h3>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={bhk_distribution}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="bhk" tickFormatter={(v) => `${v} BHK`} />
                <YAxis />
                <Tooltip formatter={(v) => `${v} Lakhs`} />
                <Bar dataKey="median_price" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3>Sq Ft vs. Price (Sample of 300 Listings &le; 5 Cr)</h3>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" dataKey="total_sqft" name="Sq Ft" />
                <YAxis type="number" dataKey="price" name="Price (L)" />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter data={scatter_sample} fill="#1d4ed8" fillOpacity={0.55} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
