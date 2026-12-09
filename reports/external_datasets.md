# External datasets

Generated: 2026-12-09T03:06:51+00:00

Used only to test the shipped models on language from another domain. Downloads go to
`data/external/raw/` and are not committed.

| Dataset | Licence | Provenance | Status | Rows | Unique texts | Duplicate share |
|---|---|---|---|---:|---:|---:|
| [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) | CC0: Public Domain | synthetic (template-generated), not real support records | downloaded | 8,469 | 8,325 | 1.7% |
| [Flipkart Product Customer Reviews](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset) | not stated on the dataset page | not stated by the author | downloaded | 205,050 | 10,405 | 94.9% |
| [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) | CC0: Public Domain | real customer reviews published by a clothing retailer | downloaded | 22,641 | 22,634 | 0.0% |
| [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) | CC BY-NC-SA 4.0 (non-commercial) | real public tweets | not_downloaded | — | — | — |

## Customer Support Ticket Dataset

- Provenance: synthetic (template-generated), not real support records
- Provenance check: The author does not call the set real. The file supports this: every one of the 8,469 descriptions still contains the template tokens {product_purchased} or {error_message}, unsubstituted. The text is generated from a small number of sentence templates; the 32 most common descriptions repeat 20-25 times. Tickets, names, emails and dates were made by a generator, not exported from a support desk.
- Texts that keep an unfilled template token, measured in the file: 100.0%
- Label source: Ticket Type and Ticket Priority columns, as published by the dataset author
- Dropped before any use: Customer Name, Customer Email, Customer Age, Customer Gender
- SHA-256: `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`
- complaint_type: {'Returns & Refunds': 1752, 'Technical Issue': 1747, 'Billing': 1634} (labelled share 60.6%; texts with more than one label 30)
- priority: {'High': 4214, 'Medium': 2192, 'Low': 2063} (labelled share 100.0%; texts with more than one label 78)
- Complaint types excluded as unmappable: Cancellation request, Product inquiry
- Priority map: {'Low': 'Low', 'Medium': 'Medium', 'High': 'High', 'Critical': 'High'}

## Flipkart Product Customer Reviews

- Provenance: not stated by the author
- Label source: Sentiment column, as published by the dataset author (not independently verified)
- SHA-256: `76dbf0cd862347742506769d9c1e3c5b9bcbc540076474ec8a055a2f8b43a787`
- sentiment: {'Positive': 166580, 'Negative': 28232, 'Neutral': 10238} (labelled share 100.0%; texts with more than one label 218)

## Women's E-Commerce Clothing Reviews

- Provenance: real customer reviews published by a clothing retailer
- Label source: derived heuristic: Rating >= 4 Positive, 3 Neutral, <= 2 Negative. This is not a human sentiment annotation.
- SHA-256: `bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0`
- sentiment: {'Positive': 17448, 'Neutral': 2823, 'Negative': 2370} (labelled share 100.0%; texts with more than one label 0)

## Customer Support on Twitter

- Note: Over 3 million tweets. No sentiment, complaint or priority labels, so it can only serve as an unlabelled domain-shift sample. Not downloaded: size, and the non-commercial licence would restrict redistribution of any derived data.
- Provenance: real public tweets
- Label source: none
