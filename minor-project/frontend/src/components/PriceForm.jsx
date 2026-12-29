import React, { useMemo, useState } from "react";
import { formatPrice } from "../api.js";

export default function PriceForm({ areas, loading, onSubmit }) {
  const [area, setArea] = useState("Whitefield");
  const [showDropdown, setShowDropdown] = useState(false);
  const [sqft, setSqft] = useState("1350");
  const [bhk, setBhk] = useState("2");
  const [bathrooms, setBathrooms] = useState("2");
  const [askingPrice, setAskingPrice] = useState("85");
  const [localError, setLocalError] = useState("");

  const filteredAreas = useMemo(() => {
    const query = area.trim().toLowerCase();
    const list = query
      ? areas.filter((item) => item.toLowerCase().includes(query))
      : areas;
    return [...list.slice(0, 25), "other"];
  }, [area, areas]);

  function handleSubmit(e) {
    e.preventDefault();
    setLocalError("");

    const cleanArea = area.trim();
    const sqftNum = Number(sqft);
    const bhkNum = Number(bhk);
    const bathNum = Number(bathrooms);
    const priceNum = Number(askingPrice);

    if (!cleanArea) {
      setLocalError("Please enter or select a Bengaluru area.");
      return;
    }
    if (!Number.isFinite(sqftNum) || sqftNum <= 0) {
      setLocalError("Square feet must be a positive number.");
      return;
    }
    if (!Number.isInteger(bhkNum) || bhkNum < 1) {
      setLocalError("BHK must be a whole number of at least 1.");
      return;
    }
    if (!Number.isInteger(bathNum) || bathNum < 1) {
      setLocalError("Bathrooms must be a whole number of at least 1.");
      return;
    }
    if (!Number.isFinite(priceNum) || priceNum <= 0) {
      setLocalError("Asking price (in Lakhs) must be a positive number.");
      return;
    }

    onSubmit({
      area: cleanArea,
      sqft: sqftNum,
      bhk: bhkNum,
      bathrooms: bathNum,
      asking_price: priceNum,
    });
  }

  return (
    <form className="card" onSubmit={handleSubmit}>
      <h2>Property Details</h2>
      {localError && <div className="error-box">{localError}</div>}

      <div className="form-group">
        <label htmlFor="area-input">Locality / Area</label>
        <input
          id="area-input"
          type="text"
          value={area}
          placeholder="Search Bengaluru area (e.g. Whitefield)..."
          autoComplete="off"
          onFocus={() => setShowDropdown(true)}
          onBlur={() => setTimeout(() => setShowDropdown(false), 160)}
          onChange={(e) => {
            setArea(e.target.value);
            setShowDropdown(true);
          }}
        />
        {showDropdown && filteredAreas.length > 0 && (
          <div className="area-dropdown" role="listbox">
            {filteredAreas.map((item) => (
              <div
                key={item}
                className="area-option"
                onMouseDown={() => {
                  setArea(item);
                  setShowDropdown(false);
                }}
              >
                {item === "other" ? "other (rare / unlisted area)" : item}
              </div>
            ))}
          </div>
        )}
        <div className="hint">
          {areas.length} frequent areas loaded. Unlisted areas default to low-confidence &ldquo;other&rdquo;.
        </div>
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="sqft-input">Total Sq Ft</label>
          <input
            id="sqft-input"
            type="number"
            min="100"
            max="50000"
            step="1"
            value={sqft}
            onChange={(e) => setSqft(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label htmlFor="price-input">Asking Price (Lakhs)</label>
          <input
            id="price-input"
            type="number"
            min="1"
            max="50000"
            step="0.5"
            value={askingPrice}
            onChange={(e) => setAskingPrice(e.target.value)}
          />
          <div className="hint">Formatted: {formatPrice(askingPrice)}</div>
        </div>
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="bhk-input">BHK</label>
          <input
            id="bhk-input"
            type="number"
            min="1"
            max="20"
            step="1"
            value={bhk}
            onChange={(e) => setBhk(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label htmlFor="bath-input">Bathrooms</label>
          <input
            id="bath-input"
            type="number"
            min="1"
            max="20"
            step="1"
            value={bathrooms}
            onChange={(e) => setBathrooms(e.target.value)}
          />
        </div>
      </div>

      <button className="submit-btn" type="submit" disabled={loading}>
        {loading ? "Checking price..." : "Check Asking Price"}
      </button>
    </form>
  );
}
