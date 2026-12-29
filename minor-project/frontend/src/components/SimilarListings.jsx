import React from "react";
import { formatPrice } from "../api.js";

export default function SimilarListings({ listings }) {
  if (!listings || listings.length === 0) return null;

  return (
    <div className="card">
      <h3>5 Similar Training Listings</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Location</th>
              <th>Sq Ft</th>
              <th>BHK</th>
              <th>Bath</th>
              <th>Price</th>
              <th>Price / Sq Ft</th>
            </tr>
          </thead>
          <tbody>
            {listings.map((item, idx) => (
              <tr key={`${item.location}-${idx}`}>
                <td>{item.location}</td>
                <td>{item.total_sqft}</td>
                <td>{item.bhk}</td>
                <td>{item.bath}</td>
                <td>{formatPrice(item.price_lakhs)}</td>
                <td>₹{item.price_per_sqft.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
