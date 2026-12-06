# Project words

- **Eligible sale:** A sale in class category 01, 02, or 03, priced at least $10,000, matched to a PLUTO lot with a valid ZIP.
- **Comparison window:** The 12 months before the sale date, ending the day before the sale.
- **Above median:** The sale price is greater than the median of eligible sales in that ZIP and comparison window. A tie counts as 0.
- **Prediction-time feature:** A property detail we can get from the address and proposed date by finding its PLUTO lot.
- **Training row:** One eligible 2025 sale with at least 20 earlier comparison sales. Keep repeat sales as separate rows.

