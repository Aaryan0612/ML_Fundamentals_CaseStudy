(function () {
  const DATA = window.PROJECT_DATA;
  const META = DATA.metadata;
  const MATH = DATA.model_math;
  const POINTS = DATA.sample_points;

  // -------------------------------------------------------------------------
  // Top Tab Navigation
  // -------------------------------------------------------------------------
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(btn.dataset.tab);
      panel.classList.add("active");
      if (btn.dataset.tab === "tab-model") {
        drawPolyLab();
      }
      if (btn.dataset.tab === "tab-syllabus") {
        renderActiveModuleCanvas();
      }
    });
  });

  // -------------------------------------------------------------------------
  // TAB 1: Interactive 8-Stage Pipeline Flow
  // -------------------------------------------------------------------------
  const FLOW_STAGES = [
    {
      num: "Stage 1",
      title: "Synthetic Data",
      file: "src/generate_dataset.py → generate_electricity_dataset(1000, 42)",
      plain: "Before teaching a model, we need examples. Since real smart-meter bills are private, we built a physics-based generator for 1,000 households using fixed seed 42 (so everyone gets the exact same dataset). Above 28 °C, AC usage bends sharply upward; below 18 °C, water-heaters add load; 15 inputs are left blank (NaN) on purpose to simulate messy real data.",
      io: "Output: data/electricity_consumption.csv (1,000 rows × 6 columns; target range 103.2–998.9 kWh, mean 440.97 kWh).",
      vivaQ: "Why didn't you put missing values in the target column?",
      vivaA: "You cannot train or evaluate supervised ML on fabricated ground-truth answers (missing targets must be dropped). Only input features get imputed inside the pipeline."
    },
    {
      num: "Stage 2",
      title: "80:20 Split",
      file: "src/train_models.py → train_test_split(..., test_size=0.20, random_state=42)",
      plain: "Imagine giving a student the final exam questions to study with—they'd get 100% by memorizing, not learning. So we lock 200 households in a vault (the Test Set) right at the start and only show 800 households (the Training Set) to our algorithms.",
      io: "800 rows (X_train, y_train) + 200 rows (X_test, y_test) locked until final evaluation.",
      vivaQ: "What is data leakage and how does this split prevent it?",
      vivaA: "Data leakage happens when test-set statistics (like mean, median, or standard deviation) influence training. Splitting BEFORE any imputer or scaler ensures the 200 test rows stay 100% unseen."
    },
    {
      num: "Stage 3",
      title: "ColumnTransformer",
      file: "src/train_models.py → build_preprocessor()",
      plain: "Models only understand clean numbers, not words like 'Summer' or blank cells (NaN). ColumnTransformer acts like a two-lane factory: Lane 1 fills numeric blanks with the median and standardizes scales (StandardScaler); Lane 2 turns 'season' into four 0/1 flags (OneHotEncoder). For Polynomial Ridge, Lane 1 also adds squared & interaction terms.",
      io: "Raw 5 columns (with NaNs & strings) → Clean standardized numeric + one-hot matrix.",
      vivaQ: "Why use OneHotEncoder for season instead of 0, 1, 2, 3?",
      vivaA: "Encoding Spring=0, Monsoon=1, Winter=2, Summer=3 tricks regression into thinking Summer is '3× Spring'. One-Hot Encoding creates independent 0/1 flags with no fake ordering."
    },
    {
      num: "Stage 4",
      title: "Nested 5×5 CV",
      file: "src/train_models.py → cross_validate(GridSearchCV(..., cv=inner_cv), cv=outer_cv)",
      plain: "If you tune knobs (hyperparameters) using the test set, you leak test knowledge. Instead, we use two loops inside the 800 training rows: the Inner 5 folds tune knobs (like Ridge alpha or Tree max_depth), and the Outer 5 folds measure fair generalization error on folds that never voted on the knobs.",
      io: "Unbiased Outer CV MAE, RMSE (± std), and R² for all 4 candidate models.",
      vivaQ: "Why is Nested CV better than regular k-fold CV after GridSearchCV?",
      vivaA: "Running GridSearchCV once on all training data and then running CV on the winner leaks hyperparameter selection across folds. Nested CV keeps tuning strictly inside each outer fold."
    },
    {
      num: "Stage 5",
      title: "Pick & Tune Winner",
      file: "src/train_models.py → cv_df['CV_RMSE'].idxmin()",
      plain: "We compare all 4 models strictly by their mean Outer CV RMSE—never peeking at the 200-row test set. Polynomial Regression (Degree 2, Ridge) wins (22.79 kWh CV RMSE vs 28.93 for Random Forest). Only AFTER choosing the winner do we evaluate all 4 final pipelines once on the untouched test set.",
      io: "Winner: Polynomial Regression (Degree 2, Ridge), alpha=0.1 → Test MAE 16.88, Test RMSE 21.57, Test R² 0.9839.",
      vivaQ: "Why did Polynomial Ridge beat Random Forest on this dataset?",
      vivaA: "Electricity consumption follows smooth continuous curves (temperature²) and interactions (temp × appliances). Degree-2 polynomial fits smooth curves directly, while Random Forest approximates curves with blocky step functions."
    },
    {
      num: "Stage 6",
      title: "Joblib + Metadata",
      file: "models/electricity_consumption_pipeline.joblib & model_metadata.json",
      plain: "Instead of retraining every time a user opens the website, we freeze the ENTIRE pipeline (preprocessing + fitted Ridge model) into one compressed 2.2 KB file using Joblib. We also save all exact metrics and parameters to model_metadata.json so the app, README, and PDF report stay 100% synchronized.",
      io: "2.22 KB .joblib artifact + ground-truth model_metadata.json.",
      vivaQ: "Why save the whole Pipeline instead of just the Ridge model?",
      vivaA: "If you save only Ridge, production code must manually re-compute training medians and scaler means. Saving the Pipeline guarantees identical preprocessing at inference time."
    },
    {
      num: "Stage 7",
      title: "WattWise Web App",
      file: "app.py (hosted on Railway)",
      plain: "Streamlit loads the saved .joblib brain and .json metrics to give users 3 household presets, live kWh predictions, what-if counterfactual deltas (+4 °C, -2 appliances, -50 kWh), illustrative/custom bill ranges, and all 7 analytical graphs. If Joblib ever hits a version mismatch in the cloud, it rebuilds the EXACT same Polynomial Ridge model.",
      io: "Live interactive web app at https://electricity-predictor-production.up.railway.app",
      vivaQ: "What happens if scikit-learn versions differ on the cloud server?",
      vivaA: "load_pipeline() catches the unpickle error, reads best_model and best_model_hyperparameters from model_metadata.json, and retrains that exact architecture on the 80% training split."
    },
    {
      num: "Stage 8",
      title: "Pytest Verification",
      file: "tests/test_pipeline.py (10 passed)",
      plain: "Automated engineering tests confirm the dataset has 1,000 rows & 0 missing targets, deterministic seed=42 reproduction, missing-value (NaN) prediction without crashing, physical sanity (Peak Summer > Mild Spring), and exact agreement between metadata and the saved model.",
      io: "pytest -v → 10 passed in ~12 seconds.",
      vivaQ: "What does test_prediction_physical_sanity verify?",
      vivaA: "It verifies the model learned real-world physics: higher summer temperature predicts more kWh than mild spring, and reducing appliances lowers predicted kWh."
    }
  ];

  const flowStrip = document.getElementById("flow-strip");
  const flowDetail = document.getElementById("flow-detail");

  function renderFlowStage(idx) {
    flowStrip.innerHTML = "";
    FLOW_STAGES.forEach((st, i) => {
      const btn = document.createElement("button");
      btn.className = "flow-node" + (i === idx ? " active" : "");
      btn.innerHTML = `<div class="step-num">${st.num}</div><div class="step-title">${st.title}</div>`;
      btn.addEventListener("click", () => renderFlowStage(i));
      flowStrip.appendChild(btn);
      if (i < FLOW_STAGES.length - 1) {
        const arr = document.createElement("span");
        arr.className = "flow-arrow";
        arr.textContent = "→";
        flowStrip.appendChild(arr);
      }
    });
    const cur = FLOW_STAGES[idx];
    flowDetail.innerHTML = `
      <span class="badge badge-teal">${cur.num}</span>
      <span class="badge badge-blue" style="margin-left:0.35rem;">${cur.file}</span>
      <h3 style="margin-top:0.55rem;">${cur.title}</h3>
      <p style="margin:0.35rem 0;">${cur.plain}</p>
      <div class="callout callout-blue" style="margin:0.6rem 0;"><strong>Input / Output:</strong> ${cur.io}</div>
      <div class="callout callout-amber" style="margin:0.6rem 0 0;">
        <strong>Viva Q: ${cur.vivaQ}</strong><br />
        <span><strong>Answer:</strong> ${cur.vivaA}</span>
      </div>
    `;
  }
  renderFlowStage(0);

  // -------------------------------------------------------------------------
  // TAB 2: Chart Decoder (All 7 Graphs)
  // -------------------------------------------------------------------------
  const CHARTS = [
    {
      id: "01",
      title: "01. Feature & Target Distributions",
      img: "../graphs/01_eda_distributions.png",
      lookAt: [
        "Top-left histogram: target electricity consumption spans ~103 to ~999 kWh with a right tail (mean 441 kWh > median 418 kWh).",
        "Bottom-right bar chart: Summer has the most households (308), followed by Winter (258), Monsoon (237), and Spring (197).",
        "Household size peaks around 3–5 members; appliance count centers near 8."
      ],
      sayThis: "This exploratory plot checks that all 1,000 synthetic records follow realistic household distributions without impossible values (like negative kWh or 0 °C in summer). The slight right-skew in consumption comes from high-usage summer AC households.",
      why: "Always inspect distributions before modeling (Module I & II) so you catch data-entry errors, skewness, or imbalanced categories early.",
      trickyQ: "Why is the mean (440.97 kWh) higher than the median (418.30 kWh)?",
      trickyA: "Because extreme summer cooling households pull the average upward (right-skewed distribution), whereas the median sits at the 50th percentile."
    },
    {
      id: "02",
      title: "02. Correlation Heatmap",
      img: "../graphs/02_correlation_heatmap.png",
      lookAt: [
        "Bottom row ('Consumption kWh'): Previous Usage has the strongest linear correlation (r = +0.87), followed by Appliance Count (r = +0.77) and Household Size (r = +0.74).",
        "Notice the dark red block among Household Size, Previous Usage, and Appliance Count (r = 0.76 to 0.90) — that's multicollinearity!",
        "Look at Temperature (°C): near-zero correlation (r = -0.05 to 0.08) with household size/appliances, yet r = +0.40 with Consumption — independent weather signal!"
      ],
      sayThis: "The correlation matrix measures linear association (Pearson r from -1 to +1). Previous usage, appliances, and household size move together strongly, while temperature supplies fresh seasonal information—and its moderate linear r (+0.40) hints that temperature's true effect is curved (non-linear), not a straight line!",
      why: "Explains both why Ridge regularization helps (handling correlated features) and why linear correlation alone understates non-linear features like temperature.",
      trickyQ: "Why did Temperature only have r = 0.40 here, yet ranked #1 (33.1%) in Permutation Importance?",
      trickyA: "Pearson r only detects straight-line relationships. Consumption rises in BOTH cold winters (<18 °C) and hot summers (>28 °C), forming a U/J-curve whose linear r looks small even though its predictive impact in Polynomial Ridge is huge!"
    },
    {
      id: "03",
      title: "03. Seasonal & Thermal Curve",
      img: "../graphs/03_seasonal_consumption.png",
      lookAt: [
        "Left boxplot: Summer's median line (~538 kWh) sits noticeably higher than Winter (~399 kWh), Monsoon (~377 kWh), and Spring (~365 kWh).",
        "Right scatter plot: Between 20 °C and 28 °C, consumption stays moderate. Above ~28–30 °C (yellow Summer dots), consumption bends steeply upward toward 1,000 kWh!",
        "Below ~18 °C (purple Winter dots), consumption ticks slightly upward again due to water-heater/heating load."
      ],
      sayThis: "This chart proves the core physics of the problem: electricity usage has a non-linear J-shaped relationship with ambient temperature. Because the curve bends steeply above 28 °C, a straight-line Linear Regression model systematically under-predicts hot summer days.",
      why: "Provides the visual 'smoking gun' justifying why we tested Polynomial Regression (Degree 2) and non-linear tree models.",
      trickyQ: "What do the box, horizontal line, and circles in the left boxplot represent?",
      trickyA: "The box spans the 25th to 75th percentile (IQR), the bold black line inside is the median (50th percentile), whiskers show typical range, and circles are statistical outliers."
    },
    {
      id: "04",
      title: "04. Four-Model Comparison",
      img: "../graphs/04_model_comparison.png",
      lookAt: [
        "Light blue bars = Outer 5-Fold CV (used to pick the winner fairly); Dark blue bars = Untouched 20% Test Set (final exam).",
        "Look at the second pair ('Poly Deg-2 (Ridge)'): lowest MAE (17.09 CV / 16.88 Test), lowest RMSE (22.79 CV / 21.57 Test), and highest R² (0.9776 CV / 0.9839 Test).",
        "Notice Linear Reg. and Decision Tree have nearly double the error (~35–40 kWh RMSE), and Random Forest sits in between (~29 kWh RMSE)."
      ],
      sayThis: "We evaluated all four models using Nested 5-Fold Cross-Validation on the 800 training rows and selected Polynomial Regression (Degree 2, Ridge) because it achieved the lowest mean Outer CV RMSE (22.79 kWh). On the untouched test set, it reduced RMSE by 46.2% compared to Linear Regression.",
      why: "Demonstrates rigorous model selection without peeking at the test set, and compares both error metrics (MAE, RMSE) and goodness-of-fit (R²).",
      trickyQ: "Why show BOTH Outer CV bars and Held-Out Test bars?",
      trickyA: "Outer CV shows stability across 5 folds during model selection; Held-Out Test confirms that the chosen model generalizes to completely unseen households with no overfitting."
    },
    {
      id: "05",
      title: "05. Actual vs. Predicted Scatter",
      img: "../graphs/05_actual_vs_predicted.png",
      lookAt: [
        "The red dashed diagonal line is y = x (where Predicted equals Actual with zero error).",
        "Blue dots represent the 200 unseen test households. Almost every dot hugs the red diagonal tightly from ~120 kWh all the way up to ~1,000 kWh.",
        "Dots above the line were slightly over-predicted; dots below were slightly under-predicted."
      ],
      sayThis: "This parity plot compares the model's predictions against actual test consumption across all 200 held-out households. Because the dots cluster tightly around the y = x line across both small and large homes (R² = 0.9839), the model doesn't break down at high consumption.",
      why: "A single R² number hides whether a model fails on expensive high-consumption homes; this plot proves accuracy holds across the whole range.",
      trickyQ: "If R² is 0.9839, why aren't the dots 100% on the red line?",
      trickyA: "The dataset includes realistic random household noise (σ = 18 kWh) representing unpredictable daily habits, so an RMSE around 21.57 kWh is very close to the theoretical limit!"
    },
    {
      id: "06",
      title: "06. Residual Error Diagnostics",
      img: "../graphs/06_residuals_analysis.png",
      lookAt: [
        "Residual = Actual − Predicted. Zero (red dashed line) means zero error.",
        "Left plot ('Residuals vs Predicted'): Dots look like an even random cloud around 0 from 120 to 1,000 kWh — no U-shape and no widening cone (homoscedasticity!).",
        "Right plot ('Error Histogram'): Symmetric bell-shaped curve centered right at 0 kWh, mostly within ±45 kWh."
      ],
      sayThis: "Residual diagnostics check if our model left any systematic pattern behind. Because residuals are randomly scattered around zero with constant spread and form a zero-centered bell curve, Polynomial Ridge captured the true signal and left only random noise.",
      why: "If residuals showed a U-shape, it would prove underfitting (missing a curve). Showing zero pattern is the gold standard proof of a well-specified regression model.",
      trickyQ: "Why do under-prediction and over-prediction errors matter in real life?",
      trickyA: "Under-prediction shocks families with unexpectedly high bills and risks grid peak-load shortages; over-prediction inflates household budgets and wastes reserved generation."
    },
    {
      id: "07",
      title: "07. Permutation Feature Importance",
      img: "../graphs/07_feature_importance.png",
      lookAt: [
        "Bars rank which raw input hurts Test RMSE the most when its column is randomly shuffled.",
        "Rank 1: Ambient Temperature (°C) = 33.1% (+81.63 kWh RMSE jump if shuffled).",
        "Rank 2 & 3: Previous Usage (23.9%) and Appliance Count (23.2%), followed by Household Size (13.5%) and Season (6.2%)."
      ],
      sayThis: "Permutation importance shuffles one feature at a time on the test set to measure how much accuracy drops. Ambient Temperature ranks #1 (33.1%) because our degree-2 polynomial model uses temperature both directly and inside quadratic/interaction terms with appliances and household size.",
      why: "Unlike tree-split importance (which is biased toward high-cardinality numeric columns), permutation importance works identically on ANY model inside a Pipeline.",
      trickyQ: "Why is Household Size only 13.5% even though bigger families clearly use more power?",
      trickyA: "Because Previous Usage and Appliance Count already carry much of household size's signal (r = 0.76–0.89), so shuffling Household Size alone leaves those correlated clues intact."
    }
  ];

  const chartPills = document.getElementById("chart-pills");
  const chartBody = document.getElementById("chart-decoder-body");

  function renderChartDecoder(idx) {
    chartPills.innerHTML = "";
    CHARTS.forEach((c, i) => {
      const b = document.createElement("button");
      b.className = "btn" + (i === idx ? " active" : "");
      b.textContent = c.title;
      b.addEventListener("click", () => renderChartDecoder(i));
      chartPills.appendChild(b);
    });
    const cur = CHARTS[idx];
    chartBody.innerHTML = `
      <div class="chart-frame">
        <img src="${cur.img}" alt="${cur.title}" />
      </div>
      <div>
        <h3 style="font-size:1.2rem; margin-bottom:0.5rem;">${cur.title}</h3>
        <div class="callout callout-teal">
          <strong>Where to point your finger first:</strong>
          <ul style="margin:0.35rem 0 0; padding-left:1.2rem;">
            ${cur.lookAt.map((li) => `<li style="margin-bottom:0.25rem;">${li}</li>`).join("")}
          </ul>
        </div>
        <div class="callout callout-blue">
          <strong>Say this in your viva (10-second summary):</strong><br />
          ${cur.sayThis}
        </div>
        <p style="font-size:0.9rem;"><strong>Why this chart exists:</strong> ${cur.why}</p>
        <div class="callout callout-amber">
          <strong>Tricky Examiner Follow-Up: ${cur.trickyQ}</strong><br />
          ${cur.trickyA}
        </div>
      </div>
    `;
  }
  renderChartDecoder(0);

  // -------------------------------------------------------------------------
  // TAB 3: Model & Math Playground
  // -------------------------------------------------------------------------
  // Lab A: Real dataset temperature vs consumption 1D Polynomial + Ridge solver
  const tempTrain = [];
  const tempTest = [];
  POINTS.forEach((p, idx) => {
    const pt = { x: p.temperature_c, y: p.electricity_consumption_kwh, season: p.season };
    if (idx % 5 === 0) tempTest.push(pt);
    else tempTrain.push(pt);
  });

  function solveLinearSystem(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      let maxRow = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[maxRow][col])) maxRow = r;
      }
      [M[col], M[maxRow]] = [M[maxRow], M[col]];
      const pivot = Math.abs(M[col][col]) < 1e-10 ? 1e-10 : M[col][col];
      for (let r = col + 1; r < n; r++) {
        const factor = M[r][col] / pivot;
        for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
      }
    }
    const w = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let sum = M[i][n];
      for (let j = i + 1; j < n; j++) sum -= M[i][j] * w[j];
      w[i] = sum / (Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i]);
    }
    return w;
  }

  function fitPoly1D(pts, degree, alpha) {
    // Normalize x into [-1, 1] for numerical stability across degrees 1..6
    const norm = (x) => (x - 27.0) / 17.0;
    const feats = (x) => {
      const z = norm(x);
      const row = [1];
      for (let d = 1; d <= degree; d++) row.push(Math.pow(z, d));
      return row;
    };
    const m = degree + 1;
    const XtX = Array.from({ length: m }, () => new Array(m).fill(0));
    const Xty = new Array(m).fill(0);
    for (const p of pts) {
      const f = feats(p.x);
      for (let i = 0; i < m; i++) {
        Xty[i] += f[i] * p.y;
        for (let j = 0; j < m; j++) XtX[i][j] += f[i] * f[j];
      }
    }
    // Apply Ridge penalty to non-intercept weights (i >= 1)
    for (let i = 1; i < m; i++) XtX[i][i] += alpha + 1e-8;
    const w = solveLinearSystem(XtX, Xty);
    const predict = (x) => {
      const f = feats(x);
      return f.reduce((acc, v, i) => acc + v * w[i], 0);
    };
    return predict;
  }

  function calcRMSE(pts, predictFn) {
    const mse = pts.reduce((s, p) => s + Math.pow(p.y - predictFn(p.x), 2), 0) / pts.length;
    return Math.sqrt(mse);
  }

  function drawPolyLab() {
    const canvas = document.getElementById("poly-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const deg = parseInt(document.getElementById("poly-deg").value, 10);
    const alpha = parseFloat(document.getElementById("poly-alpha").value);
    document.getElementById("poly-deg-val").textContent = deg;
    document.getElementById("poly-alpha-val").textContent = alpha.toFixed(1);

    const predict = fitPoly1D(tempTrain, deg, alpha);
    const trainRmse = calcRMSE(tempTrain, predict);
    const testRmse = calcRMSE(tempTest, predict);
    document.getElementById("poly-train-rmse").textContent = `${trainRmse.toFixed(1)} kWh`;
    document.getElementById("poly-test-rmse").textContent = `${testRmse.toFixed(1)} kWh`;

    const lesson = document.getElementById("poly-lesson");
    if (deg === 1) {
      lesson.className = "callout callout-amber";
      lesson.innerHTML = "<strong>Underfitting (High Bias):</strong> A straight line (Degree 1) cannot bend upward past 28 °C. Notice it predicts too low on hot Summer days!";
    } else if (deg === 2 && alpha <= 5) {
      lesson.className = "callout callout-teal";
      lesson.innerHTML = "<strong>Just Right (Degree 2 + Light Ridge):</strong> A smooth parabola captures both the slight Winter heating rise (&lt;18 °C) and the sharp Summer AC surge (&gt;28 °C) without chasing noise!";
    } else if (deg >= 5 && alpha < 1) {
      lesson.className = "callout callout-rose";
      lesson.innerHTML = "<strong>Overfitting Risk (High Variance):</strong> High-degree curves with α near 0 bend aggressively to chase isolated points. Increase α to watch Ridge smooth the curve back down!";
    } else if (alpha >= 20) {
      lesson.className = "callout callout-amber";
      lesson.innerHTML = "<strong>Heavy Regularization:</strong> A huge α penalty shrinks polynomial weights toward zero, flattening the curve back toward a simple line.";
    } else {
      lesson.className = "callout callout-blue";
      lesson.innerHTML = `<strong>Balanced Fit:</strong> Degree ${deg} with Ridge α=${alpha.toFixed(1)} balances curve flexibility against weight stability.`;
    }

    const W = canvas.width;
    const H = canvas.height;
    const pad = { l: 54, r: 22, t: 22, b: 44 };
    ctx.clearRect(0, 0, W, H);

    const xMin = 10, xMax = 44, yMin = 50, yMax = 1050;
    const px = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
    const py = (y) => H - pad.b - ((y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

    // Grid
    ctx.strokeStyle = "#e6eeec";
    ctx.lineWidth = 1;
    [200, 400, 600, 800, 1000].forEach((yv) => {
      ctx.beginPath();
      ctx.moveTo(pad.l, py(yv));
      ctx.lineTo(W - pad.r, py(yv));
      ctx.stroke();
      ctx.fillStyle = "#526775";
      ctx.font = "11px sans-serif";
      ctx.fillText(yv, 12, py(yv) + 4);
    });
    [15, 20, 25, 30, 35, 40].forEach((xv) => {
      ctx.beginPath();
      ctx.moveTo(px(xv), pad.t);
      ctx.lineTo(px(xv), H - pad.b);
      ctx.stroke();
      ctx.fillStyle = "#526775";
      ctx.fillText(`${xv}°C`, px(xv) - 12, H - 18);
    });

    // Points
    tempTrain.forEach((p) => {
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), 3.4, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(8, 126, 120, 0.35)";
      ctx.fill();
    });
    tempTest.forEach((p) => {
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), 4.2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(217, 119, 6, 0.85)";
      ctx.fill();
    });

    // Fitted Curve
    ctx.beginPath();
    ctx.strokeStyle = "#142C3B";
    ctx.lineWidth = 3;
    for (let xv = xMin; xv <= xMax; xv += 0.35) {
      const yv = Math.max(yMin - 30, Math.min(yMax + 30, predict(xv)));
      if (xv === xMin) ctx.moveTo(px(xv), py(yv));
      else ctx.lineTo(px(xv), py(yv));
    }
    ctx.stroke();

    // Legend
    ctx.fillStyle = "rgba(8,126,120,0.7)";
    ctx.fillRect(pad.l + 10, 14, 10, 10);
    ctx.fillStyle = "#142C3B";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText("Train households", pad.l + 26, 23);
    ctx.fillStyle = "rgba(217,119,6,0.9)";
    ctx.fillRect(pad.l + 135, 14, 10, 10);
    ctx.fillStyle = "#142C3B";
    ctx.fillText("Test households", pad.l + 151, 23);
  }

  document.getElementById("poly-deg").addEventListener("input", drawPolyLab);
  document.getElementById("poly-alpha").addEventListener("input", drawPolyLab);
  document.getElementById("preset-underfit").addEventListener("click", () => {
    document.getElementById("poly-deg").value = 1;
    document.getElementById("poly-alpha").value = 0;
    drawPolyLab();
  });
  document.getElementById("preset-justright").addEventListener("click", () => {
    document.getElementById("poly-deg").value = 2;
    document.getElementById("poly-alpha").value = 0.1;
    drawPolyLab();
  });
  document.getElementById("preset-overfit").addEventListener("click", () => {
    document.getElementById("poly-deg").value = 6;
    document.getElementById("poly-alpha").value = 0;
    drawPolyLab();
  });

  // Lab B: Exact Saved Pipeline X-Ray
  function predictExactPipeline(size, prev, temp, app, season) {
    const xRaw = [size, prev, temp, app];
    const polyVals = MATH.poly_powers.map((powers) =>
      powers.reduce((prod, p, idx) => prod * Math.pow(xRaw[idx], p), 1)
    );
    const zVals = polyVals.map((v, idx) => (v - MATH.scaler_mean[idx]) / MATH.scaler_scale[idx]);
    const oheVals = MATH.ohe_categories.map((cat) => (cat === season ? 1 : 0));
    const fullVec = [...zVals, ...oheVals];
    const contribs = fullVec.map((val, idx) => ({
      name: MATH.feature_names[idx],
      z: val,
      w: MATH.coefs[idx],
      impact: val * MATH.coefs[idx]
    }));
    const pred = MATH.intercept + contribs.reduce((s, c) => s + c.impact, 0);
    return { pred, contribs };
  }

  function updateXray() {
    const size = parseInt(document.getElementById("sim-size").value, 10);
    const prev = parseFloat(document.getElementById("sim-prev").value);
    const temp = parseFloat(document.getElementById("sim-temp").value);
    const app = parseInt(document.getElementById("sim-app").value, 10);
    const season = document.getElementById("sim-season").value;

    document.getElementById("sim-size-val").textContent = size;
    document.getElementById("sim-prev-val").textContent = `${prev} kWh`;
    document.getElementById("sim-temp-val").textContent = `${temp.toFixed(1)} °C`;
    document.getElementById("sim-app-val").textContent = app;

    const { pred, contribs } = predictExactPipeline(size, prev, temp, app, season);
    document.getElementById("xray-pred").textContent = `${pred.toFixed(1)} kWh`;
    document.getElementById("xray-intercept").textContent = MATH.intercept.toFixed(1);

    const top = [...contribs]
      .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
      .slice(0, 8);
    const maxAbs = Math.max(...top.map((t) => Math.abs(t.impact)), 1);

    document.getElementById("xray-bars").innerHTML = top
      .map((t) => {
        const pct = Math.min(100, (Math.abs(t.impact) / maxAbs) * 100);
        const cls = t.impact >= 0 ? "bar-fill-pos" : "bar-fill-neg";
        const sign = t.impact >= 0 ? "+" : "";
        return `
          <div class="bar-row">
            <code>${t.name}</code>
            <div class="bar-track"><div class="${cls}" style="width:${pct.toFixed(1)}%"></div></div>
            <strong style="text-align:right; color:${t.impact >= 0 ? "var(--teal-dark)" : "var(--amber)"}">${sign}${t.impact.toFixed(1)} kWh</strong>
          </div>
        `;
      })
      .join("");
  }

  ["sim-size", "sim-prev", "sim-temp", "sim-app", "sim-season"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateXray);
  });
  function setXrayPreset(s, p, t, a, sea) {
    document.getElementById("sim-size").value = s;
    document.getElementById("sim-prev").value = p;
    document.getElementById("sim-temp").value = t;
    document.getElementById("sim-app").value = a;
    document.getElementById("sim-season").value = sea;
    updateXray();
  }
  document.getElementById("xray-spring").addEventListener("click", () => setXrayPreset(2, 190, 24.0, 5, "Spring"));
  document.getElementById("xray-summer").addEventListener("click", () => setXrayPreset(4, 410, 38.5, 10, "Summer"));
  document.getElementById("xray-winter").addEventListener("click", () => setXrayPreset(6, 560, 15.0, 14, "Winter"));

  // Render 4-model comparison table
  document.getElementById("model-table-wrap").innerHTML = `
    <table class="clean-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Outer CV MAE</th>
          <th>Outer CV RMSE (± Std)</th>
          <th>Outer CV R²</th>
          <th>Test MAE</th>
          <th>Test RMSE</th>
          <th>Test R²</th>
          <th>Why It Performed This Way</th>
        </tr>
      </thead>
      <tbody>
        ${META.model_comparison
          .map((r) => {
            const win = r.Model === META.best_model;
            const noteMap = {
              "Linear Regression": "Straight plane only — underfits summer AC curves.",
              "Polynomial Regression (Degree 2, Ridge)": "★ Winner! Smooth quadratic + interaction terms; Ridge (α=0.1) tames collinearity.",
              "Decision Tree Regressor": "Single tree creates blocky steps; higher variance across folds.",
              "Random Forest Regressor": "250 averaged trees cut variance, still step-approximates smooth curves."
            };
            return `
              <tr class="${win ? "winner-row" : ""}">
                <td>${r.Model}</td>
                <td>${r.CV_MAE.toFixed(2)}</td>
                <td>${r.CV_RMSE.toFixed(2)} ± ${r.CV_RMSE_STD.toFixed(2)}</td>
                <td>${r.CV_R2.toFixed(4)}</td>
                <td>${r.Test_MAE.toFixed(2)}</td>
                <td>${r.Test_RMSE.toFixed(2)}</td>
                <td>${r.Test_R2.toFixed(4)}</td>
                <td>${noteMap[r.Model] || ""}</td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    </table>
  `;

  drawPolyLab();
  updateXray();

  // -------------------------------------------------------------------------
  // TAB 4: Sem III Syllabus Studio (Modules I - IX)
  // -------------------------------------------------------------------------
  const MODULES = [
    {
      code: "Module I · CO1",
      title: "Introduction to ML",
      intuition: "Traditional code runs human-written rules on data to get answers. Machine Learning flips that: give it historical data + answers, and it learns the rules. Supervised learns from labeled answers; Unsupervised finds hidden groups without labels; Reinforcement learns via rewards & penalties.",
      projectLink: "Case Study 189 is Supervised Regression because we have labeled historical kWh targets (y) and predict a continuous number.",
      renderLab: (el) => {
        const scenarios = [
          { text: "Predict monthly household electricity bill in kWh", ans: "Supervised Regression" },
          { text: "Detect whether an email is Spam or Not Spam", ans: "Supervised Classification" },
          { text: "Group 10,000 utility customers into usage segments without labels", ans: "Unsupervised Clustering" },
          { text: "Train a smart thermostat to save power using hourly reward signals", ans: "Reinforcement Learning" }
        ];
        const choices = ["Supervised Regression", "Supervised Classification", "Unsupervised Clustering", "Reinforcement Learning"];
        el.innerHTML = `
          <h3>Interactive Lab: Classify the ML Problem Type</h3>
          <p class="muted">Pick the right paradigm for each real-world scenario:</p>
          <div id="m1-list"></div>
        `;
        const box = el.querySelector("#m1-list");
        scenarios.forEach((sc, i) => {
          const row = document.createElement("div");
          row.className = "control-group";
          row.innerHTML = `<div style="font-weight:600; margin-bottom:0.4rem;">${i + 1}. ${sc.text}</div>
            <div style="display:flex; flex-wrap:wrap; gap:0.4rem;">
              ${choices.map((c) => `<button class="btn m1-btn" data-ans="${c}">${c}</button>`).join("")}
            </div>
            <div class="m1-fb" style="margin-top:0.35rem; font-size:0.85rem;"></div>`;
          row.querySelectorAll(".m1-btn").forEach((b) => {
            b.addEventListener("click", () => {
              const ok = b.dataset.ans === sc.ans;
              row.querySelector(".m1-fb").innerHTML = ok
                ? `<span style="color:var(--emerald); font-weight:700;">✓ Correct!</span>`
                : `<span style="color:var(--rose); font-weight:700;">✗ Not quite — this is ${sc.ans}.</span>`;
            });
          });
          box.appendChild(row);
        });
      }
    },
    {
      code: "Module II · CO2",
      title: "Python ML Ecosystem",
      intuition: "Four libraries run 90% of Python ML: NumPy gives fast C-backed arrays; Pandas gives spreadsheet-like DataFrames; Matplotlib draws charts; Scikit-Learn gives one unified API (.fit, .transform, .predict) inside Pipelines.",
      projectLink: "generate_dataset.py uses NumPy & Pandas; train_models.py uses Scikit-Learn Pipelines & Matplotlib to export all 7 charts.",
      renderLab: (el) => {
        const libs = [
          { name: "NumPy", role: "Fast vector math (ndarray)", code: "np.maximum(0.0, temp - 28.0)", why: "Computes AC cooling surge across 1,000 rows in microseconds without Python loops." },
          { name: "Pandas", role: "Tables & CSV inspection", code: "df.groupby('season')['electricity_consumption_kwh'].mean()", why: "Loads electricity_consumption.csv, finds 15 NaNs, and compares Summer vs Spring averages." },
          { name: "Matplotlib", role: "EDA & evaluation plots", code: "ax.scatter(y_test, best_preds)", why: "Draws all 7 diagnostic PNGs in graphs/ so humans can see non-linearity and residuals." },
          { name: "Scikit-Learn", role: "Unified ML pipelines", code: "pipe.fit(X_train, y_train); pipe.predict(X_test)", why: "Bundles SimpleImputer, PolynomialFeatures, StandardScaler, OneHotEncoder, and Ridge cleanly." }
        ];
        el.innerHTML = `<h3>Interactive Lab: Click Each Library to See Its Exact Role in Case Study 189</h3>
          <div class="grid-2">${libs.map((l) => `
            <div class="callout callout-teal" style="margin:0;">
              <strong>${l.name}</strong> — <span class="muted">${l.role}</span><br />
              <code>${l.code}</code>
              <p style="margin:0.4rem 0 0; font-size:0.86rem;">${l.why}</p>
            </div>`).join("")}</div>`;
      }
    },
    {
      code: "Module III · CO2",
      title: "Preprocessing & Scaling",
      intuition: "Models crash on NaNs, misunderstand text categories, and get bullied by large-scale numbers (usage ~400 vs household size ~4). So we impute blanks with medians (resistant to outliers), one-hot encode categories, and standardize features to mean 0, std 1 — strictly inside X_train!",
      projectLink: "build_preprocessor() fills 15 missing feature entries and standardizes all 14 polynomial features before Ridge.",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Outlier & Feature Scaling Playground</h3>
          <p class="muted">Toggle the outlier below to see why <strong>Median</strong> imputation beats Mean, and compare <strong>Min-Max [0, 1]</strong> vs <strong>Standardization (z-score)</strong>:</p>
          <div style="display:flex; gap:0.5rem; margin-bottom:0.75rem;">
            <button class="btn active" id="m3-normal">Normal Household Usages [190, 320, 410, 480]</button>
            <button class="btn" id="m3-outlier">Add Extreme Outlier [190, 320, 410, 2500]</button>
          </div>
          <div id="m3-out"></div>
        `;
        const renderM3 = (withOutlier) => {
          const arr = withOutlier ? [190, 320, 410, 2500] : [190, 320, 410, 480];
          const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
          const sorted = [...arr].sort((a, b) => a - b);
          const median = (sorted[1] + sorted[2]) / 2;
          const std = Math.sqrt(arr.reduce((s, v) => s + Math.pow(v - mean, 2), 0) / arr.length);
          const mn = Math.min(...arr), mx = Math.max(...arr);
          const mm = arr.map((v) => ((v - mn) / (mx - mn)).toFixed(2));
          const zs = arr.map((v) => ((v - mean) / std).toFixed(2));
          el.querySelector("#m3-out").innerHTML = `
            <div class="grid-2">
              <div class="kpi-box"><div class="kpi-label">Mean (Sensitive to Outliers)</div><div class="kpi-num">${mean.toFixed(1)} kWh</div></div>
              <div class="kpi-box"><div class="kpi-label">Median (Used in Our Pipeline)</div><div class="kpi-num">${median.toFixed(1)} kWh</div></div>
            </div>
            <div class="callout callout-blue" style="margin-top:0.75rem;">
              <strong>Min-Max [0, 1]:</strong> <code>[${mm.join(", ")}]</code><br />
              <strong>Standardized (z-score):</strong> <code>[${zs.join(", ")}]</code>
            </div>`;
        };
        el.querySelector("#m3-normal").addEventListener("click", (e) => {
          el.querySelector("#m3-outlier").classList.remove("active");
          e.target.classList.add("active");
          renderM3(false);
        });
        el.querySelector("#m3-outlier").addEventListener("click", (e) => {
          el.querySelector("#m3-normal").classList.remove("active");
          e.target.classList.add("active");
          renderM3(true);
        });
        renderM3(false);
      }
    },
    {
      code: "Module IV · CO3",
      title: "Regression & Overfitting",
      intuition: "Regression predicts continuous numbers by minimizing squared residuals (MSE/RMSE). Underfitting (high bias) uses too simple a line; Overfitting (high variance) memorizes training noise with overly flexible curves. Ridge adds a penalty on large weights to find the sweet spot.",
      projectLink: "Linear Regression underfits (40.09 RMSE), while Polynomial Degree 2 + Ridge (alpha=0.1) hits 21.57 RMSE.",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Why RMSE Punishes Large Heatwave Errors More Than MAE</h3>
          <div class="control-group">
            <div class="control-row"><label for="m4-err">Single Big Outlier Error (kWh)</label><span class="control-val" id="m4-err-val">60 kWh</span></div>
            <input type="range" id="m4-err" min="10" max="150" step="5" value="60" />
          </div>
          <div id="m4-res" class="grid-2"></div>
        `;
        const upd = () => {
          const big = parseFloat(el.querySelector("#m4-err").value);
          el.querySelector("#m4-err-val").textContent = `${big} kWh`;
          const errs = [10, 12, 15, 13, big];
          const mae = errs.reduce((a, b) => a + b, 0) / errs.length;
          const rmse = Math.sqrt(errs.reduce((a, b) => a + b * b, 0) / errs.length);
          el.querySelector("#m4-res").innerHTML = `
            <div class="kpi-box"><div class="kpi-label">MAE (Equal Weight)</div><div class="kpi-num">${mae.toFixed(1)} kWh</div></div>
            <div class="kpi-box"><div class="kpi-label">RMSE (Squares Outliers!)</div><div class="kpi-num" style="color:var(--rose);">${rmse.toFixed(1)} kWh</div></div>`;
        };
        el.querySelector("#m4-err").addEventListener("input", upd);
        upd();
      }
    },
    {
      code: "Module V · CO3",
      title: "Classification (LogReg, KNN, Tree)",
      intuition: "Classification predicts discrete categories (e.g., Malignant vs Benign). Logistic Regression draws a straight probability boundary via the Sigmoid; KNN votes using the K closest neighbors (requires scaling!); Decision Trees split space into orthogonal boxes using Gini impurity.",
      projectLink: "Kept separate from Case Study 189 (which is regression), and demonstrated in notebooks/ml_fundamentals_syllabus_companion.ipynb on Breast Cancer.",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Compare KNN (Adjust K) vs Linear Boundary</h3>
          <div style="display:flex; flex-wrap:wrap; gap:0.75rem; align-items:center; margin-bottom:0.75rem;">
            <label style="font-weight:600;">K Neighbors: <span id="m5-k-val">3</span></label>
            <input type="range" id="m5-k" min="1" max="11" step="2" value="3" style="max-width:220px;" />
            <span class="muted" style="font-size:0.84rem;">Click anywhere on the canvas to classify a new test point!</span>
          </div>
          <canvas id="m5-canvas" class="lab-canvas" width="560" height="300"></canvas>
          <div id="m5-msg" class="callout callout-teal" style="margin-top:0.65rem;"></div>
        `;
        const cPts = [
          { x: 110, y: 210, c: 0 }, { x: 150, y: 185, c: 0 }, { x: 180, y: 240, c: 0 }, { x: 220, y: 170, c: 0 }, { x: 140, y: 120, c: 0 }, { x: 250, y: 225, c: 0 },
          { x: 340, y: 95, c: 1 }, { x: 390, y: 130, c: 1 }, { x: 430, y: 75, c: 1 }, { x: 460, y: 155, c: 1 }, { x: 370, y: 180, c: 1 }, { x: 300, y: 115, c: 1 },
          { x: 265, y: 155, c: 1 } // noisy point in middle!
        ];
        let query = { x: 240, y: 150 };
        const drawM5 = () => {
          const canvas = el.querySelector("#m5-canvas");
          const ctx = canvas.getContext("2d");
          const K = parseInt(el.querySelector("#m5-k").value, 10);
          el.querySelector("#m5-k-val").textContent = K;
          ctx.clearRect(0, 0, canvas.width, canvas.height);

          // Background decision tint
          const step = 12;
          for (let x = 0; x < canvas.width; x += step) {
            for (let y = 0; y < canvas.height; y += step) {
              const sorted = cPts.map((p) => ({ d: Math.hypot(p.x - x, p.y - y), c: p.c })).sort((a, b) => a.d - b.d).slice(0, K);
              const votes = sorted.reduce((s, p) => s + p.c, 0);
              ctx.fillStyle = votes > K / 2 ? "rgba(217, 119, 6, 0.12)" : "rgba(8, 126, 120, 0.12)";
              ctx.fillRect(x, y, step, step);
            }
          }

          // Nearest K to query
          const nearest = cPts.map((p) => ({ ...p, d: Math.hypot(p.x - query.x, p.y - query.y) })).sort((a, b) => a.d - b.d).slice(0, K);
          const votes1 = nearest.reduce((s, p) => s + p.c, 0);
          const pred = votes1 > K / 2 ? "Class B (Amber)" : "Class A (Teal)";

          nearest.forEach((p) => {
            ctx.beginPath();
            ctx.moveTo(query.x, query.y);
            ctx.lineTo(p.x, p.y);
            ctx.strokeStyle = "rgba(20,44,59,0.4)";
            ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          });

          cPts.forEach((p) => {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
            ctx.fillStyle = p.c === 0 ? "#087E78" : "#D97706";
            ctx.fill();
            ctx.strokeStyle = "#fff";
            ctx.lineWidth = 2;
            ctx.stroke();
          });

          ctx.beginPath();
          ctx.arc(query.x, query.y, 9, 0, Math.PI * 2);
          ctx.fillStyle = "#142C3B";
          ctx.fill();
          el.querySelector("#m5-msg").innerHTML = `<strong>KNN (K=${K}):</strong> Nearest ${K} neighbors voted ${K - votes1} Teal vs ${votes1} Amber → Predicted: <strong>${pred}</strong>. Notice K=1 creates an island around the noisy amber dot; larger K smooths it out!`;
        };
        el.querySelector("#m5-k").addEventListener("input", drawM5);
        el.querySelector("#m5-canvas").addEventListener("click", (ev) => {
          const rect = ev.target.getBoundingClientRect();
          query = {
            x: ((ev.clientX - rect.left) / rect.width) * ev.target.width,
            y: ((ev.clientY - rect.top) / rect.height) * ev.target.height
          };
          drawM5();
        });
        drawM5();
      }
    },
    {
      code: "Module VI · CO4",
      title: "Evaluation & Confusion Matrix",
      intuition: "Accuracy alone fails on imbalanced data (98% accuracy on 2% fraud catches 0 fraud!). Precision checks 'when we alarm, how often is it real?'; Recall checks 'of all real cases, how many did we catch?'; F1 balances both. Cross-validation ensures one lucky split doesn't fool us.",
      projectLink: "Case Study 189 uses 5×5 Nested CV + MAE, RMSE, R² because the target is continuous.",
      renderLab: (el) => {
        // 20 sample probabilities with ground truth y in {0, 1}
        const samples = [
          [0.92,1],[0.85,1],[0.78,1],[0.67,1],[0.61,1],[0.54,1],[0.47,1],[0.38,1],[0.29,1],[0.71,0],
          [0.58,0],[0.44,0],[0.39,0],[0.31,0],[0.24,0],[0.19,0],[0.15,0],[0.11,0],[0.08,0],[0.05,0]
        ];
        el.innerHTML = `
          <h3>Interactive Lab: Probability Threshold vs. Precision–Recall Trade-Off</h3>
          <div class="control-group">
            <div class="control-row"><label for="m6-th">Decision Threshold (Predict Positive if P ≥ Threshold)</label><span class="control-val" id="m6-th-val">0.50</span></div>
            <input type="range" id="m6-th" min="0.15" max="0.85" step="0.05" value="0.50" />
          </div>
          <div id="m6-out"></div>
        `;
        const upd = () => {
          const th = parseFloat(el.querySelector("#m6-th").value);
          el.querySelector("#m6-th-val").textContent = th.toFixed(2);
          let tp=0, fp=0, fn=0, tn=0;
          samples.forEach(([p, y]) => {
            const pred = p >= th ? 1 : 0;
            if (pred===1 && y===1) tp++;
            else if (pred===1 && y===0) fp++;
            else if (pred===0 && y===1) fn++;
            else tn++;
          });
          const acc = (tp+tn)/samples.length;
          const prec = tp+fp ? tp/(tp+fp) : 0;
          const rec = tp+fn ? tp/(tp+fn) : 0;
          const f1 = prec+rec ? (2*prec*rec)/(prec+rec) : 0;
          el.querySelector("#m6-out").innerHTML = `
            <div class="grid-4">
              <div class="kpi-box"><div class="kpi-label">Accuracy</div><div class="kpi-num">${(acc*100).toFixed(0)}%</div></div>
              <div class="kpi-box"><div class="kpi-label">Precision</div><div class="kpi-num">${(prec*100).toFixed(0)}%</div></div>
              <div class="kpi-box"><div class="kpi-label">Recall</div><div class="kpi-num">${(rec*100).toFixed(0)}%</div></div>
              <div class="kpi-box"><div class="kpi-label">F1-Score</div><div class="kpi-num">${(f1*100).toFixed(0)}%</div></div>
            </div>
            <table class="clean-table" style="margin-top:0.75rem;">
              <thead><tr><th>Confusion Matrix</th><th>Predicted Negative (0)</th><th>Predicted Positive (1)</th></tr></thead>
              <tbody>
                <tr><td><strong>Actual Negative (0)</strong></td><td style="background:var(--emerald-soft);">TN = ${tn}</td><td style="background:var(--rose-soft);">FP = ${fp} (False Alarm)</td></tr>
                <tr><td><strong>Actual Positive (1)</strong></td><td style="background:var(--rose-soft);">FN = ${fn} (Missed!)</td><td style="background:var(--emerald-soft);">TP = ${tp}</td></tr>
              </tbody>
            </table>`;
        };
        el.querySelector("#m6-th").addEventListener("input", upd);
        upd();
      }
    },
    {
      code: "Module VII · CO4",
      title: "K-Means & Clustering",
      intuition: "No labels! K-Means picks K centroids, assigns every point to its nearest centroid, and moves centroids to cluster centers until stable. The Elbow Method plots Within-Cluster Sum of Squares (WCSS) vs K — pick the bend where extra clusters stop helping much. Hierarchical builds a merge tree (dendrogram) without picking K first.",
      projectLink: "Demonstrated in the companion notebook on synthetic customer blobs (make_blobs) with Elbow + Ward dendrogram.",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Watch K-Means Assign & Converge (3 Natural Blobs)</h3>
          <div style="display:flex; flex-wrap:wrap; gap:0.5rem; align-items:center; margin-bottom:0.75rem;">
            <label style="font-weight:600;">Clusters K:</label>
            <select id="m7-k"><option value="2">K = 2</option><option value="3" selected>K = 3 (Elbow!)</option><option value="4">K = 4</option></select>
            <button class="btn btn-primary" id="m7-step">Step Centroids →</button>
            <button class="btn" id="m7-reset">Reset</button>
            <span class="badge badge-teal" id="m7-wcss">WCSS: --</span>
          </div>
          <canvas id="m7-canvas" class="lab-canvas" width="560" height="280"></canvas>
        `;
        const blobs = [
          [110,80],[135,105],[95,115],[145,75],[120,130],[160,95],
          [320,210],[350,195],[310,235],[365,225],[335,180],[295,215],
          [440,85],[465,110],[420,115],[475,80],[450,130],[415,90]
        ];
        const colors = ["#087E78", "#D97706", "#2563EB", "#DC2626"];
        let centroids = [];
        const initCentroids = (K) => {
          centroids = [[250, 150], [280, 140], [260, 180], [240, 130]].slice(0, K).map((c) => [...c]);
        };
        const drawM7 = () => {
          const canvas = el.querySelector("#m7-canvas");
          const ctx = canvas.getContext("2d");
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          let wcss = 0;
          blobs.forEach(([x, y]) => {
            let best = 0, bestD = Infinity;
            centroids.forEach(([cx, cy], idx) => {
              const d = Math.pow(x - cx, 2) + Math.pow(y - cy, 2);
              if (d < bestD) { bestD = d; best = idx; }
            });
            wcss += bestD;
            ctx.beginPath();
            ctx.arc(x, y, 6.5, 0, Math.PI * 2);
            ctx.fillStyle = colors[best];
            ctx.fill();
          });
          centroids.forEach(([cx, cy], idx) => {
            ctx.fillStyle = "#142C3B";
            ctx.font = "bold 18px sans-serif";
            ctx.fillText("✕", cx - 7, cy + 6);
            ctx.strokeStyle = colors[idx];
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(cx, cy, 13, 0, Math.PI * 2);
            ctx.stroke();
          });
          el.querySelector("#m7-wcss").textContent = `WCSS: ${Math.round(wcss)}`;
        };
        const stepM7 = () => {
          const K = centroids.length;
          const sums = Array.from({ length: K }, () => [0, 0, 0]);
          blobs.forEach(([x, y]) => {
            let best = 0, bestD = Infinity;
            centroids.forEach(([cx, cy], idx) => {
              const d = Math.pow(x - cx, 2) + Math.pow(y - cy, 2);
              if (d < bestD) { bestD = d; best = idx; }
            });
            sums[best][0] += x; sums[best][1] += y; sums[best][2] += 1;
          });
          centroids = centroids.map((c, idx) => sums[idx][2] ? [sums[idx][0]/sums[idx][2], sums[idx][1]/sums[idx][2]] : c);
          drawM7();
        };
        initCentroids(3);
        el.querySelector("#m7-k").addEventListener("change", (e) => { initCentroids(parseInt(e.target.value, 10)); drawM7(); });
        el.querySelector("#m7-step").addEventListener("click", stepM7);
        el.querySelector("#m7-reset").addEventListener("click", () => { initCentroids(parseInt(el.querySelector("#m7-k").value, 10)); drawM7(); });
        drawM7();
      }
    },
    {
      code: "Module VIII · CO5",
      title: "PCA, Bagging & Boosting",
      intuition: "Too many correlated features cause the curse of dimensionality. PCA rotates axes to find orthogonal Principal Components keeping maximum variance. Ensembles combine weak trees: Bagging (Random Forest) trains trees in parallel to cut variance; Boosting trains trees sequentially to fix previous mistakes and cut bias.",
      projectLink: "Random Forest was one of our 4 evaluated candidates (Test RMSE 28.84 kWh, beating single Decision Tree 34.78 kWh via bagging!).",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Find Principal Component 1 (Rotate Axis to Maximize Variance)</h3>
          <div class="control-group">
            <div class="control-row"><label for="m8-ang">Projection Axis Angle</label><span class="control-val" id="m8-ang-val">0°</span></div>
            <input type="range" id="m8-ang" min="0" max="180" step="2" value="0" />
          </div>
          <canvas id="m8-canvas" class="lab-canvas" width="560" height="270"></canvas>
          <div id="m8-msg" class="callout callout-teal" style="margin-top:0.65rem;"></div>
        `;
        // Tilted ~32 deg cloud centered at (0,0)
        const raw = [
          [-95,-58],[-75,-40],[-60,-46],[-45,-20],[-25,-28],[-10,4],[12,-6],[28,22],[48,26],[68,45],[88,52],[102,66],
          [-55,-18],[-15,-22],[22,12],[55,44],[-82,-54],[78,38]
        ];
        const totalVar = raw.reduce((s, [x, y]) => s + x*x + y*y, 0) / raw.length;
        const drawM8 = () => {
          const canvas = el.querySelector("#m8-canvas");
          const ctx = canvas.getContext("2d");
          const deg = parseInt(el.querySelector("#m8-ang").value, 10);
          el.querySelector("#m8-ang-val").textContent = `${deg}°`;
          const rad = (deg * Math.PI) / 180;
          const ux = Math.cos(rad), uy = -Math.sin(rad); // canvas y-down
          const cx = canvas.width / 2, cy = canvas.height / 2;
          ctx.clearRect(0, 0, canvas.width, canvas.height);

          // Axis line
          ctx.beginPath();
          ctx.moveTo(cx - ux * 240, cy - uy * 240);
          ctx.lineTo(cx + ux * 240, cy + uy * 240);
          ctx.strokeStyle = "#087E78";
          ctx.lineWidth = 2.5;
          ctx.stroke();

          let projVar = 0;
          raw.forEach(([x, y]) => {
            const dot = x * ux + (-y) * uy;
            projVar += dot * dot;
            const px = cx + x, py = cy - y;
            const qx = cx + dot * ux, qy = cy + dot * uy;
            ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(qx, qy);
            ctx.strokeStyle = "rgba(82,103,117,0.3)"; ctx.stroke();
            ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = "#2563EB"; ctx.fill();
            ctx.beginPath(); ctx.arc(qx, qy, 4, 0, Math.PI * 2);
            ctx.fillStyle = "#D97706"; ctx.fill();
          });
          projVar /= raw.length;
          const retained = (projVar / totalVar) * 100;
          el.querySelector("#m8-msg").innerHTML = `<strong>Retained Variance: ${retained.toFixed(1)}%</strong> — Rotate toward ~32° to align with the data's natural spread (PC1) and minimize reconstruction error (gray lines)!`;
        };
        el.querySelector("#m8-ang").addEventListener("input", drawM8);
        drawM8();
      }
    },
    {
      code: "Module IX · CO5",
      title: "Neural Nets, Joblib & Deploy",
      intuition: "A single Perceptron computes one straight boundary (w·x + b) — so it fails on non-linear XOR! Adding a hidden layer with ReLU activations (MLPClassifier) bends boundaries smoothly. Finally, Joblib serializes your Pipeline to disk so production apps predict in milliseconds without retraining.",
      projectLink: "Case Study 189 saves the Pipeline with joblib.dump(..., compress=3) and serves it live via app.py on Railway.",
      renderLab: (el) => {
        el.innerHTML = `
          <h3>Interactive Lab: Why Perceptron Fails XOR &amp; MLP Solves It</h3>
          <div style="display:flex; gap:0.5rem; margin-bottom:0.75rem;">
            <button class="btn active" id="m9-perc">1. Single Perceptron (1 Line → Max 75%)</button>
            <button class="btn" id="m9-mlp">2. 2-Layer MLP (Hidden Layer → 100%)</button>
          </div>
          <canvas id="m9-canvas" class="lab-canvas" width="460" height="240"></canvas>
          <div id="m9-msg" class="callout callout-amber" style="margin-top:0.65rem;"></div>
        `;
        const drawM9 = (isMLP) => {
          const canvas = el.querySelector("#m9-canvas");
          const ctx = canvas.getContext("2d");
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const pts = [[120,65,0],[340,175,0],[120,175,1],[340,65,1]];
          if (!isMLP) {
            ctx.fillStyle = "rgba(8,126,120,0.1)";
            ctx.fillRect(0, 0, canvas.width, 120);
            ctx.fillStyle = "rgba(217,119,6,0.1)";
            ctx.fillRect(0, 120, canvas.width, 120);
            ctx.beginPath(); ctx.moveTo(0, 120); ctx.lineTo(canvas.width, 120);
            ctx.strokeStyle = "#142C3B"; ctx.lineWidth = 2.5; ctx.stroke();
            el.querySelector("#m9-msg").className = "callout callout-amber";
            el.querySelector("#m9-msg").innerHTML = "<strong>Perceptron Limit:</strong> Opposite corners (XOR) share the same class, so NO single straight line can ever separate Teal from Amber!";
          } else {
            ctx.fillStyle = "rgba(8,126,120,0.12)";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = "rgba(217,119,6,0.18)";
            ctx.beginPath();
            ctx.moveTo(0, 110); ctx.lineTo(250, 240); ctx.lineTo(0, 240); ctx.closePath(); ctx.fill();
            ctx.beginPath();
            ctx.moveTo(210, 0); ctx.lineTo(460, 0); ctx.lineTo(460, 130); ctx.closePath(); ctx.fill();
            el.querySelector("#m9-msg").className = "callout callout-teal";
            el.querySelector("#m9-msg").innerHTML = "<strong>MLP Hidden Layer Power:</strong> Combining two hidden neurons bends the decision space to isolate both diagonal Amber corners cleanly (100%)!";
          }
          pts.forEach(([x, y, c]) => {
            ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2);
            ctx.fillStyle = c === 0 ? "#087E78" : "#D97706";
            ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5; ctx.stroke();
          });
        };
        el.querySelector("#m9-perc").addEventListener("click", (e) => {
          el.querySelector("#m9-mlp").classList.remove("active");
          e.target.classList.add("active");
          drawM9(false);
        });
        el.querySelector("#m9-mlp").addEventListener("click", (e) => {
          el.querySelector("#m9-perc").classList.remove("active");
          e.target.classList.add("active");
          drawM9(true);
        });
        drawM9(false);
      }
    }
  ];

  let activeModuleIdx = 0;
  function renderActiveModuleCanvas() {
    const nav = document.getElementById("syllabus-nav");
    const body = document.getElementById("syllabus-content");
    nav.innerHTML = "";
    MODULES.forEach((m, idx) => {
      const btn = document.createElement("button");
      btn.className = "mod-btn" + (idx === activeModuleIdx ? " active" : "");
      btn.innerHTML = `<div class="mod-code">${m.code}</div><div class="mod-title">${m.title}</div>`;
      btn.addEventListener("click", () => {
        activeModuleIdx = idx;
        renderActiveModuleCanvas();
      });
      nav.appendChild(btn);
    });
    const m = MODULES[activeModuleIdx];
    body.innerHTML = `
      <div class="card card-accent">
        <span class="badge badge-teal">${m.code}</span>
        <h2 style="margin-top:0.45rem;">${m.title}</h2>
        <p>${m.intuition}</p>
        <div class="callout callout-blue"><strong>Connection to Case Study 189:</strong> ${m.projectLink}</div>
      </div>
      <div class="card" id="mod-lab-box"></div>
    `;
    m.renderLab(document.getElementById("mod-lab-box"));
  }
  renderActiveModuleCanvas();

  // -------------------------------------------------------------------------
  // TAB 5: Viva Simulator & Flashcards
  // -------------------------------------------------------------------------
  const QUIZ = [
    {
      q: "Why did we split 80:20 BEFORE calling SimpleImputer or StandardScaler?",
      opts: [
        "To make the CSV file smaller on disk",
        "To prevent data leakage from test-set medians/variances into training",
        "Because Scikit-Learn cannot scale 1,000 rows at once"
      ],
      ans: 1,
      exp: "Fitting imputers or scalers on all 1,000 rows leaks test statistics into training, inflating accuracy artificially."
    },
    {
      q: "How was the winning model chosen in Case Study 189?",
      opts: [
        "Lowest held-out Test RMSE",
        "Highest training R²",
        "Lowest mean Outer 5-Fold CV RMSE inside Nested Cross-Validation"
      ],
      ans: 2,
      exp: "Selecting by mean Outer CV RMSE keeps the 200-row test set completely untouched during model selection and hyperparameter tuning."
    },
    {
      q: "Why did Polynomial Regression (Degree 2, Ridge) beat Linear Regression?",
      opts: [
        "It drops temperature from the model",
        "It captures smooth thermal curves (temperature_c²) and temperature × appliance interactions",
        "It trains 250 decision trees"
      ],
      ans: 1,
      exp: "AC usage surges non-linearly above 28 °C; degree-2 features model that curve while Ridge (α=0.1) prevents multicollinearity blow-up."
    },
    {
      q: "Which feature ranked #1 in Permutation Importance on our winning model?",
      opts: [
        "Ambient Temperature (°C) at 33.13%",
        "Household Size at 55.0%",
        "Season at 42.0%"
      ],
      ans: 0,
      exp: "Shuffling Ambient Temperature (°C) increased Test RMSE by +81.63 kWh (33.13% relative importance)."
    },
    {
      q: "What does a zero-centered, random scatter in Residuals vs. Predicted indicate?",
      opts: [
        "Severe underfitting",
        "Unbiased predictions with roughly constant error variance (homoscedasticity)",
        "Data leakage in the test set"
      ],
      ans: 1,
      exp: "No curved pattern remains in the residuals, meaning the model captured the systematic relationship cleanly."
    },
    {
      q: "Which algorithm requires feature scaling most urgently?",
      opts: [
        "Decision Tree & Random Forest",
        "KNN, K-Means, PCA & Ridge Regression",
        "None of them ever need scaling"
      ],
      ans: 1,
      exp: "Distance-based (KNN, K-Means), variance-based (PCA), and regularized linear models (Ridge) depend directly on feature magnitudes."
    }
  ];

  let quizIdx = 0, quizScore = 0, quizAnswered = false;
  function renderQuiz() {
    const box = document.getElementById("quiz-box");
    if (quizIdx >= QUIZ.length) {
      box.innerHTML = `
        <div class="callout callout-teal">
          <h3>Quiz Complete: ${quizScore} / ${QUIZ.length}</h3>
          <p>${quizScore >= 5 ? "You're ready to crush the viva!" : "Review the Chart Decoder & Syllabus tabs once and retry!"}</p>
          <button class="btn btn-primary" id="quiz-restart">Restart Quiz</button>
        </div>`;
      box.querySelector("#quiz-restart").addEventListener("click", () => { quizIdx = 0; quizScore = 0; quizAnswered = false; renderQuiz(); });
      return;
    }
    const item = QUIZ[quizIdx];
    box.innerHTML = `
      <div style="font-size:0.82rem; font-weight:700; color:var(--teal);">Question ${quizIdx + 1} of ${QUIZ.length} · Score: ${quizScore}</div>
      <div class="viva-q" style="margin-top:0.35rem;">${item.q}</div>
      <div id="q-opts"></div>
      <div id="q-fb"></div>
    `;
    const optsEl = box.querySelector("#q-opts");
    item.opts.forEach((o, i) => {
      const b = document.createElement("button");
      b.className = "quiz-opt";
      b.textContent = o;
      b.addEventListener("click", () => {
        if (quizAnswered) return;
        quizAnswered = true;
        if (i === item.ans) {
          b.classList.add("correct");
          quizScore++;
        } else {
          b.classList.add("wrong");
          optsEl.children[item.ans].classList.add("correct");
        }
        box.querySelector("#q-fb").innerHTML = `
          <div class="callout callout-blue" style="margin-top:0.65rem;">${item.exp}</div>
          <button class="btn btn-primary" id="q-next" style="margin-top:0.4rem;">${quizIdx + 1 === QUIZ.length ? "See Score" : "Next Question →"}</button>
        `;
        box.querySelector("#q-next").addEventListener("click", () => { quizIdx++; quizAnswered = false; renderQuiz(); });
      });
      optsEl.appendChild(b);
    });
  }
  renderQuiz();

  const FLASHCARDS = [
    { tag: "Case Study 189", q: "Why is this dataset synthetic and what limitation does that create?", a: "src/generate_dataset.py generates 1,000 rows using physical formulas (seed=42) because real household meter data is private. Therefore, R² = 0.9839 proves performance on this synthetic distribution—not real utility billing accuracy." },
    { tag: "Case Study 189", q: "Explain MAE = 16.88 kWh vs RMSE = 21.57 kWh in plain English.", a: "On average, predictions are off by ±16.88 kWh (MAE). RMSE (21.57 kWh) is slightly higher because squaring errors penalizes rare larger errors during extreme summer heatwaves." },
    { tag: "Case Study 189", q: "What is inside models/electricity_consumption_pipeline.joblib?", a: "One complete Scikit-Learn Pipeline containing the ColumnTransformer (median SimpleImputer, Degree-2 PolynomialFeatures, StandardScaler, most-frequent imputer, OneHotEncoder) plus the fitted Ridge(alpha=0.1) model." },
    { tag: "CO1–CO2", q: "Difference between Normalization (Min-Max) and Standardization (Z-score)?", a: "Min-Max squeezes values into [0, 1] (sensitive to outliers). Standardization shifts data to mean 0 and std 1 (preferred for PCA, KNN, Ridge, and neural nets)." },
    { tag: "CO3", q: "Why is Polynomial Regression still considered a linear model?", a: "Because the prediction is linear in the learned weights w (ŷ = w₀ + w₁x + w₂x²), even though the input features x² and x₁·x₂ are non-linear." },
    { tag: "CO4", q: "When do you optimize Recall over Precision?", a: "When missing a positive case (False Negative) is dangerous—such as cancer screening or fraud detection—even if it causes a few extra False Alarms." },
    { tag: "CO5", q: "Bagging vs. Boosting in one sentence?", a: "Bagging (Random Forest) trains independent trees in parallel on bootstrap samples to reduce variance; Boosting trains shallow trees sequentially to fix prior errors and reduce bias." },
    { tag: "CO5", q: "Why can a single Perceptron not solve XOR?", a: "XOR is not linearly separable—no single straight line in 2D can separate (0,0)/(1,1) from (0,1)/(1,0). A hidden layer with non-linear activation (MLP) solves it." }
  ];

  let cardFilter = "All";
  function renderFlashcards() {
    const tags = ["All", "Case Study 189", "CO1–CO2", "CO3", "CO4", "CO5"];
    const fEl = document.getElementById("viva-filters");
    fEl.innerHTML = "";
    tags.forEach((t) => {
      const b = document.createElement("button");
      b.className = "btn" + (t === cardFilter ? " active" : "");
      b.textContent = t;
      b.addEventListener("click", () => { cardFilter = t; renderFlashcards(); });
      fEl.appendChild(b);
    });
    const list = cardFilter === "All" ? FLASHCARDS : FLASHCARDS.filter((c) => c.tag === cardFilter);
    const cEl = document.getElementById("viva-cards");
    cEl.innerHTML = list
      .map((c, idx) => `
        <div class="viva-card">
          <span class="badge badge-teal">${c.tag}</span>
          <div class="viva-q" style="margin-top:0.35rem;">${c.q}</div>
          <button class="btn toggle-ans" data-idx="${idx}">Show Answer</button>
          <div class="viva-a" style="display:none;">${c.a}</div>
        </div>
      `)
      .join("");
    cEl.querySelectorAll(".toggle-ans").forEach((b) => {
      b.addEventListener("click", () => {
        const ans = b.nextElementSibling;
        const open = ans.style.display === "block";
        ans.style.display = open ? "none" : "block";
        b.textContent = open ? "Show Answer" : "Hide Answer";
      });
    });
  }
  renderFlashcards();
})();
