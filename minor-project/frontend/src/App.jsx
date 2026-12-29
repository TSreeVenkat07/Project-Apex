import React, { useEffect, useState } from "react";
import { checkPrice, fetchAreas, fetchInsights, fetchMetrics } from "./api.js";
import DataInsights from "./components/DataInsights.jsx";
import ModelPerformance from "./components/ModelPerformance.jsx";
import PriceForm from "./components/PriceForm.jsx";
import ResultCard from "./components/ResultCard.jsx";
import SimilarListings from "./components/SimilarListings.jsx";

const TABS = [
  { id: "check", label: "Check a Price" },
  { id: "insights", label: "Data Insights" },
  { id: "performance", label: "Model Performance" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("check");
  const [areas, setAreas] = useState([]);
  const [result, setResult] = useState(null);
  const [checkLoading, setCheckLoading] = useState(false);
  const [checkError, setCheckError] = useState("");

  const [insights, setInsights] = useState(null);
  const [insightsLoading, setInsightsLoading] = useState(false);
  const [insightsError, setInsightsError] = useState("");

  const [metrics, setMetrics] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [metricsError, setMetricsError] = useState("");

  useEffect(() => {
    fetchAreas()
      .then((data) => setAreas(data.areas || []))
      .catch((err) => setCheckError(`Could not load areas: ${err.message}`));
  }, []);

  useEffect(() => {
    if (activeTab === "insights" && !insights && !insightsLoading) {
      setInsightsLoading(true);
      setInsightsError("");
      fetchInsights()
        .then(setInsights)
        .catch((err) => setInsightsError(err.message))
        .finally(() => setInsightsLoading(false));
    }
    if (activeTab === "performance" && !metrics && !metricsLoading) {
      setMetricsLoading(true);
      setMetricsError("");
      fetchMetrics()
        .then(setMetrics)
        .catch((err) => setMetricsError(err.message))
        .finally(() => setMetricsLoading(false));
    }
  }, [activeTab, insights, insightsLoading, metrics, metricsLoading]);

  async function handleCheckPrice(payload) {
    setCheckLoading(true);
    setCheckError("");
    try {
      const res = await checkPrice(payload);
      setResult(res);
    } catch (err) {
      setCheckError(err.message);
    } finally {
      setCheckLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <h1>FairGhar</h1>
          <p>Is this Bengaluru house fairly priced?</p>
        </div>
        <nav className="tabs" aria-label="Primary navigation">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      <div className="disclaimer-banner">
        <strong>Disclaimer:</strong> This tool is built for project and educational purposes
        only — do not entirely depend on it for real estate decisions. Estimates are based on
        historical online listing data, not registered sale prices or a formal property valuation.
        Property age is not included in the dataset.
      </div>

      {activeTab === "check" && (
        <>
          {checkError && <div className="error-box">{checkError}</div>}
          <div className="grid-2">
            <PriceForm areas={areas} loading={checkLoading} onSubmit={handleCheckPrice} />
            <ResultCard result={result} />
          </div>
          {result && <SimilarListings listings={result.similar_listings} />}
        </>
      )}

      {activeTab === "insights" && (
        <DataInsights
          insights={insights}
          loading={insightsLoading}
          error={insightsError}
        />
      )}

      {activeTab === "performance" && (
        <ModelPerformance
          metrics={metrics}
          loading={metricsLoading}
          error={metricsError}
        />
      )}
    </div>
  );
}
