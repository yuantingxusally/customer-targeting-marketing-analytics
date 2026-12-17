# Data

This project uses the **Customer Personality Analysis** dataset from Kaggle:

https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis

The raw data are not redistributed in this repository.

To reproduce the analysis:

1. Download `marketing_campaign.csv` from the Kaggle page above. The file is tab-separated and contains 2,240 customer records with 29 columns.
2. Place it in the project root (next to this repository's `README.md`).
3. From the project root, run:

   ```bash
   python src/data_cleaning.py
   ```

   This produces `marketing_campaign_cleaned.csv`, which the remaining scripts and notebooks read from the current working directory.

Cleaning drops rows with missing income and implausible birth years and engineers features such as total spending, age, number of children, and campaign-acceptance summaries. The final analysis sample contains 2,213 customers.
