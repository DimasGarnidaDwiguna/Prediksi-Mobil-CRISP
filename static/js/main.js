/**
 * AutoML Predict — Car Price Prediction
 * Frontend interaction script
 */

"use strict";

/** Collect form values and call /predict API */
async function predictPrice() {
  const btn = document.getElementById("predict-btn");
  const resultBox = document.getElementById("result-box");
  const resultPrice = document.getElementById("result-price");
  const resultNote = document.getElementById("result-note");

  // Collect inputs
  const payload = {
    Engine_size:     parseFloat(document.getElementById("engine_size").value),
    Horsepower:      parseFloat(document.getElementById("horsepower").value),
    Wheelbase:       parseFloat(document.getElementById("wheelbase").value),
    Width:           parseFloat(document.getElementById("width").value),
    Length:          parseFloat(document.getElementById("length").value),
    Curb_weight:     parseFloat(document.getElementById("curb_weight").value),
    Fuel_capacity:   parseFloat(document.getElementById("fuel_capacity").value),
    Fuel_efficiency: parseFloat(document.getElementById("fuel_efficiency").value),
    Vehicle_type:    document.getElementById("vehicle_type").value,
  };

  // Validate
  for (const [key, val] of Object.entries(payload)) {
    if (typeof val === "number" && isNaN(val)) {
      showError(`Please enter a valid value for ${key.replace(/_/g, " ")}.`);
      return;
    }
  }

  // Loading state
  btn.textContent = "⏳ Predicting…";
  btn.classList.add("loading");
  resultBox.classList.add("hidden");

  try {
    const res  = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.success) {
      resultPrice.textContent = `$${data.price.toFixed(2)}K`;
      resultNote.textContent  =
        `Estimated full price: USD ${data.price_full.toLocaleString("en-US", {
          minimumFractionDigits: 0,
          maximumFractionDigits: 0,
        })} · Powered by Linear Regression`;
      resultBox.classList.remove("hidden");

      // Smooth scroll
      resultBox.scrollIntoView({ behavior: "smooth", block: "center" });
    } else {
      showError(data.error || "Prediction failed.");
    }
  } catch (err) {
    showError("Network error. Make sure the server is running.");
    console.error(err);
  } finally {
    btn.textContent = "🔮 Predict Price";
    btn.classList.remove("loading");
  }
}

function showError(msg) {
  const resultBox   = document.getElementById("result-box");
  const resultPrice = document.getElementById("result-price");
  const resultNote  = document.getElementById("result-note");

  resultPrice.textContent = "⚠️ Error";
  resultNote.textContent  = msg;
  resultBox.style.borderColor = "rgba(239,68,68,.5)";
  resultBox.style.background  = "rgba(239,68,68,.08)";
  resultBox.classList.remove("hidden");

  // Reset style after 4s
  setTimeout(() => {
    resultBox.style.borderColor = "";
    resultBox.style.background  = "";
  }, 4000);
}

/** Allow pressing Enter in inputs to trigger prediction */
document.addEventListener("DOMContentLoaded", () => {
  const inputs = document.querySelectorAll("input[type='number'], select");
  inputs.forEach(el => {
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") predictPrice();
    });
  });
});
