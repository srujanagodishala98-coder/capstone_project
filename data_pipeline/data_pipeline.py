import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import sqlite3


#Task1: Scrape the first 5 pages of books from http://books.toscrape.com and save the data to a CSV file.

BASE_URL = "http://books.toscrape.com/catalogue/"
START_URL = BASE_URL + "page-1.html"

def get_soup(url):
    response = requests.get(url)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")

def scrape_books(pages=5):
    books_data = []
    for page in range(1, pages+1):
        url = BASE_URL + f"page-{page}.html"
        soup = get_soup(url)

        # Each book is inside <article class="product_pod">
        books = soup.find_all("article", class_="product_pod")
        for book in books:
            title = book.h3.a["title"]
            price = book.find("p", class_="price_color").text.strip()
            star_rating = book.p["class"][1]  # e.g. "Three"
            availability = book.find("p", class_="instock availability").text.strip()
            
            # To get category, follow the book link
            book_url = BASE_URL + book.h3.a["href"]
            book_soup = get_soup(book_url)
            category = book_soup.find("ul", class_="breadcrumb").find_all("li")[2].text.strip()

            books_data.append({
                "title": title,
                "price": price,
                "star_rating": star_rating,
                "availability": availability,
                "category": category
            })
    return books_data

# Scrape first 5 pages (~100 books)
books = scrape_books(pages=5)

# Convert to DataFrame
df = pd.DataFrame(books)

# Save to CSV
df.to_csv("books_dataset.csv", index=False)

print("Scraped", len(df), "books")
print(df.head())


# Load dataset
df = pd.read_csv("books_dataset.csv")

# --- 1. Clean price column ---
def parse_price(p):
    try:
        return float(p.replace("Â£", "").strip())
    except:
        return np.nan  # mark invalid for imputation

df["price_gbp"] = df["price"].apply(parse_price)

# Median imputation for price
median_price = df["price_gbp"].median()
df["price_gbp"].fillna(median_price, inplace=True)

# --- 2. Convert star rating text to integer ---
rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

def parse_rating(r):
    try:
        return rating_map[r.strip()]
    except:
        return np.nan

df["rating"] = df["star_rating"].apply(parse_rating)

# Median imputation for rating
median_rating = int(df["rating"].median())
df["rating"].fillna(median_rating, inplace=True)

# --- 3. Parse availability into boolean ---
def parse_availability(a):
    if isinstance(a, str) and "In stock" in a:
        return True
    elif isinstance(a, str) and "Out of stock" in a:
        return False
    else:
        return None  # invalid categorical → drop row

df["in_stock"] = df["availability"].apply(parse_availability)

# Drop rows where availability failed to parse
df = df.dropna(subset=["in_stock"])

# --- 4. Final cleaned dataset ---
cleaned_df = df[["title", "price_gbp", "rating", "in_stock", "category"]]

# --- 5. Save cleaned dataset to CSV ---
cleaned_df.to_csv("books_dataset_clean.csv", index=False)

print("✅ Cleaned dataset saved as books_dataset_clean.csv")


# Load the cleaned dataset
df = pd.read_csv("books_dataset_clean.csv")

# --- Fixed baseline conversion rate ---
GBP_TO_INR = 105.50  # project-defined constant

# --- Convert price_gbp to price_inr ---
df["price_inr"] = df["price_gbp"] * GBP_TO_INR

# --- Save updated dataset ---
df.to_csv("books_dataset_with_inr.csv", index=False)

print("✅ Converted prices saved in books_dataset_with_inr.csv")
print(df.head())




# Connect to SQLite (creates file if not exists)
conn = sqlite3.connect("books.db")
cursor = conn.cursor()

# Drop tables if they already exist
cursor.execute("DROP TABLE IF EXISTS books;")
cursor.execute("DROP TABLE IF EXISTS categories;")

# Categories table
cursor.execute("""
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT UNIQUE
);
""")

# Books table
cursor.execute("""
CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT,
    price_gbp REAL,
    price_inr REAL,
    rating INTEGER,
    in_stock INTEGER,
    category_id INTEGER,
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);
""")

conn.commit()
conn.close()



# Load cleaned dataset
df = pd.read_csv("books_dataset_with_inr.csv")

# Connect to SQLite (creates file if not exists)
conn = sqlite3.connect("books.db")
cursor = conn.cursor()

# Create tables
cursor.execute("DROP TABLE IF EXISTS books;")
cursor.execute("DROP TABLE IF EXISTS categories;")

cursor.execute("""
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT UNIQUE
);
""")

cursor.execute("""
CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT,
    price_gbp REAL,
    price_inr REAL,
    rating INTEGER,
    in_stock INTEGER,
    category_id INTEGER,
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
);
""")

# Insert categories
categories = df["category"].unique()
for i, cat in enumerate(categories, start=1):
    cursor.execute("INSERT INTO categories (category_id, category_name) VALUES (?, ?)", (i, cat))

# Map category names to IDs
cat_map = {cat: i+1 for i, cat in enumerate(categories)}

# Insert books
for idx, row in df.iterrows():
    cursor.execute("""
    INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (row["title"], row["price_gbp"], row["price_inr"], row["rating"], int(row["in_stock"]), cat_map[row["category"]]))

conn.commit()

# Verify data insertion
cursor.execute("SELECT COUNT(*) FROM books;")
book_count = cursor.fetchone()[0]
print(f"Successfully inserted {book_count} books into the database.")

conn.close()





# Connect to the existing SQLite database
conn = sqlite3.connect("books.db")

# Query 1: Select title, price_inr from books where rating = 5
df_rating_5 = pd.read_sql("SELECT title, price_inr FROM books WHERE rating = 5;", conn)
print("Books with Rating 5:")
print(df_rating_5.head())

# Query 2 & 3: Select title, rating, price_inr ordered by rating DESC, price_inr ASC LIMIT 10
df_top_10_books = pd.read_sql("SELECT title, rating, price_inr FROM books ORDER BY rating DESC, price_inr ASC LIMIT 10;", conn)
print("\nTop 10 Books by Rating and Price:")
print(df_top_10_books.head(10))

# Query 4: Select distinct category_id from books
df_distinct_categories = pd.read_sql("SELECT DISTINCT category_id FROM books;", conn)
print("\nDistinct Category IDs:")
print(df_distinct_categories.head())

# Query 5: Select title, price_gbp from books where rating in (4, 5)
df_rating_4_5 = pd.read_sql("SELECT title, price_gbp FROM books WHERE rating IN (4, 5);", conn)
print("\nBooks with Rating 4 or 5:")
print(df_rating_4_5.head())

# Query 6: Join books and categories and order by rating
df_books_categories_join = pd.read_sql("""
SELECT b.title, b.rating, c.category_name
FROM books b
JOIN categories c ON b.category_id = c.category_id
ORDER BY b.rating DESC
LIMIT 10;
""", conn)
print("\nTop 10 Books with Category Name:")
print(df_books_categories_join.head(10))

# Removed conn.close() from here



# Read SQL query results into DataFrames
df_top_books = pd.read_sql("SELECT title, rating FROM books ORDER BY rating DESC LIMIT 10;", conn)
df_join = pd.read_sql("""
SELECT b.title, b.rating, c.category_name
FROM books b
JOIN categories c ON b.category_id = c.category_id
ORDER BY b.rating DESC
LIMIT 10;
""", conn)

print(df_top_books.head())
print(df_join.head())

# Close the connection after all queries are executed
conn.close()


# Load categories separately
categories_df = pd.DataFrame({"category_id": list(cat_map.values()), "category_name": list(cat_map.keys())})

# Merge manually
merged_df = pd.merge(df, categories_df, left_on="category", right_on="category_name")
result = merged_df[["title", "rating", "category_name"]].sort_values(by="rating", ascending=False).head(10)

print(result)
