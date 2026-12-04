# 3-minute demo script

1. **Problem (20 sec):** We predict three labels from one customer-feedback message: sentiment, complaint type, and priority.
2. **Data (30 sec):** Show the 30,000-row dataset, its columns, and EDA charts. Explain that exact duplicate feedback wording is grouped during the split.
3. **Traditional ML + NLP (40 sec):** Show TF-IDF converting text into weighted word/phrase features, then Logistic Regression for each target. Mention grouped cross-validation and the tuned complaint classifier.
4. **ANN (40 sec):** Explain the text-vectorization, embedding, average pooling, hidden layer, dropout, and softmax output for priority. Compare the ANN with its Logistic Regression baseline on the same holdout set.
5. **Application (40 sec):** Enter a sample message and optionally provide channel/customer/order details for priority. Inspect the three predictions and confidence values. Explain that priority varies for identical text in this dataset, confidence is not certainty, and people should review high-impact decisions.
6. **Close (10 sec):** Summarize limitations: synthetic/repeated language, possible near-duplicates, and no production monitoring or probability calibration.
