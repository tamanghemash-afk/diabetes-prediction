const form = document.querySelector("#prediction-form");

if (form) {
  const predictButton = document.querySelector("#predict-button");
  const buttonLabel = document.querySelector(".button-label");
  const spinner = document.querySelector(".spinner");
  const formError = document.querySelector("#form-error");
  const resultCard = document.querySelector("#result-card");
  const resultIcon = document.querySelector("#result-icon");
  const resultEyebrow = document.querySelector("#result-eyebrow");
  const resultTitle = document.querySelector("#result-title");
  const resultDescription = document.querySelector("#result-description");
  const scoreWrap = document.querySelector("#score-wrap");
  const scoreValue = document.querySelector("#score-value");
  const scoreBar = document.querySelector("#score-bar");

  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }

  function setLoading(loading) {
    predictButton.disabled = loading;
    buttonLabel.textContent = loading ? "Calculating…" : "Get my estimate";
    spinner.hidden = !loading;
  }

  function showResult(data) {
    const positive = Number(data.prediction) === 1;
    resultCard.classList.remove("result-empty", "result-positive", "result-negative");
    resultCard.classList.add(positive ? "result-positive" : "result-negative");
    resultIcon.textContent = positive ? "!" : "✓";
    resultEyebrow.textContent = "MODEL PREDICTION";
    resultTitle.textContent = data.label || (positive ? "Diabetic" : "Non-Diabetic");
    resultDescription.textContent = positive
      ? "The trained model classified these measurements in its positive class. This is an estimate for education, not a diagnosis."
      : "The trained model classified these measurements in its negative class. This does not rule out diabetes or replace medical testing.";
    scoreWrap.hidden = !Number.isFinite(Number(data.probability));
    if (!scoreWrap.hidden) {
      const probability = Math.min(1, Math.max(0, Number(data.probability)));
      scoreValue.textContent = `${(probability * 100).toFixed(1)}%`;
      scoreBar.style.width = `${probability * 100}%`;
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    formError.hidden = true;
    if (!form.reportValidity()) return;

    const payload = {};
    for (const [key, value] of new FormData(form).entries()) {
      if (value !== "") payload[key] = Number(value);
    }

    setLoading(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item) => item.msg).join(" ")
          : data.detail;
        throw new Error(detail || "The prediction could not be completed.");
      }
      showResult(data);
      resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (error) {
      showError(error instanceof TypeError
        ? "Could not reach the server. Make sure the application is running and try again."
        : error.message);
    } finally {
      setLoading(false);
    }
  });

  form.addEventListener("reset", () => {
    formError.hidden = true;
    resultCard.classList.remove("result-positive", "result-negative");
    resultCard.classList.add("result-empty");
    resultIcon.textContent = "✳";
    resultEyebrow.textContent = "MODEL RESULT";
    resultTitle.textContent = "Your result will appear here";
    resultDescription.textContent = "Complete the form and submit it to get an estimate from the trained model.";
    scoreWrap.hidden = true;
    scoreValue.textContent = "—";
    scoreBar.style.width = "0";
  });
}
