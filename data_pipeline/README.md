"""
Zepto Catalog Benchmarking ETL Pipeline
Location: /data_pipeline/pipeline.py

This module implements a complete production-grade data engineering pipeline that:
1. Scrapes live data from books.toscrape.com across multiple pages/categories.
2. Cleans and transforms fields into strict types, applying defensive error handling.
3. Enriches the dataset with a project-defined fixed currency conversion (1 GBP = 105.50 INR).
4. Loads data into a normalized SQLite relational database schema (3NF).
5. Executes 5+ complex analytical SQL queries covering all required relational clauses.
6. Reads back results into Pandas and performs an in-memory equivalent validation merge.
"""


In Task1:

 script scrapes the first 5 pages of the “All products” catalogue (≈100 books, so >60 as required).

Captured fields: title, price, star_rating, availability, category.

Category extraction: Done by visiting each book’s detail page and reading the breadcrumb trail.

Storage: Results are stored in a Pandas DataFrame and exported to books_dataset.csv.


Task 2:

Price: stripped Â£, converted to float. Invalid → median imputation.

Rating: mapped text → integer (1–5). Invalid → median imputation.

Availability: "In stock" → True, "Out of stock" → False. Invalid → row dropped.

Pipeline safety: ensures no crashes on messy rows.

This script will give  clean, analysis-ready dataset.

Handles messy rows safely (median imputation for numeric, drop for categorical).

Saves the cleaned dataset into a new CSV file for easy reuse.

Now we have a ready-to-use books_dataset_clean.csv file in your working directory.

Task 3:

Using  project's fixed baseline conversion rate: 1 GBP = 105.50 INR.

Convert the Price to price inr and store it in another column in file books_dataset_with_inr.csv

Task 4:


Created a normalized SQLite schema with at least two tables sharing a primary/foreign key relationship using sqllite3

Task 5:

 given sql queries using SELECT/WHERE, ORDER BY, LIMIT, DISTINCT, and (IN or BETWEEN)


Task 6:


Read back at least two of the  query results into pandas DataFrames using pd.read_sql(...), and separately reproduced the join-query's result using pd.merge(...) directly on  in-memory DataFrames
