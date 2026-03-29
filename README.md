<img width="1169" height="653" alt="image" src="https://github.com/user-attachments/assets/580e34d0-ff49-4f78-bdcf-ca8bba84707e" />


📊 Number of anomalies detected:
Isolation Forest (IF) → 126 (5.02%)
LOF → 126 (5.02%)
DBSCAN → 14 (0.56%)
Consensus (≥2 models) → 66 (2.63%)
🧠 2. Model Behavior Interpretation
🟦 Isolation Forest
Detects anomalies globally (based on isolation)
Finds more anomalies (5%)
Captures extreme values (high amounts, unusual patterns)

👉 ✔️ Good for fraud detection at scale
👉 ❗ May include some false positives

🟧 LOF (Local Outlier Factor)
Detects anomalies based on local density
Also finds 5% anomalies
Captures contextual fraud (e.g., unusual compared to neighbors)

👉 ✔️ Good for subtle / hidden fraud
👉 ❗ Sensitive to noise

🟪 DBSCAN
Density-based clustering
Detects very few anomalies (0.56%)

👉 ✔️ Very precise
👉 ❗ But misses many fraud cases (low recall)

⚠️ In banking → this is risky because:

Missing fraud = financial loss

📈 3. Distribution Insights (Very Important)

From your histograms:

IF & LOF anomalies → mostly high transaction amounts
DBSCAN → only extreme outliers

👉 Interpretation:

Fraud tends to appear in high-value transactions
DBSCAN is too strict
⏱️ 4. Anomalies by Time
IF & LOF show increase over time
DBSCAN almost flat

👉 Suggests:

Fraud patterns evolve → IF & LOF adapt better
🤝 5. Consensus Analysis (MOST IMPORTANT)
66 transactions detected by ≥2 models
This is your HIGH-CONFIDENCE FRAUD SET

👉 In real banking:

This is what goes to investigation team
🏆 6. Final Answer — Best Model?
❌ Not DBSCAN
Too conservative
Misses fraud → dangerous
⚖️ IF vs LOF
Criteria	Winner
Scalability	✅ Isolation Forest
Detection power	=
Stability	✅ Isolation Forest
Business usage	✅ Isolation Forest
🥇 ✅ FINAL VERDICT

👉 Best single model: → Isolation Forest

👉 Best real-world strategy:

🔥 Combine models (Ensemble approach)
