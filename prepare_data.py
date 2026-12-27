from pathlib import Path

import pandas as pd

folder = Path.home() / "Downloads" / "E-commerce data"

def load(name, **kwargs):
    return pd.read_csv(folder / f"{name}.csv", **kwargs)

items = load("olist_order_items_dataset")
orders = load("olist_orders_dataset")
products = load("olist_products_dataset")
customers = load("olist_customers_dataset")
names = load("product_category_name_translation")
reviews = load("olist_order_reviews_dataset", usecols=["order_id", "review_score"])
payments = load("olist_order_payments_dataset")

# One row per order for reviews and payments, so the joins never duplicate rows.
review_by_order = reviews.groupby("order_id", as_index=False)["review_score"].mean()
payments = payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
payment_by_order = payments.groupby("order_id", as_index=False).agg(
    payment_type=("payment_type", "first"),            # type of the largest payment
    payment_installments=("payment_installments", "max"))

# join the tables using their shared ID columns
sales = (items
    .merge(orders, on="order_id", how="left")
    .merge(products, on="product_id", how="left")
    .merge(names, on="product_category_name", how="left")
    .merge(customers, on="customer_id", how="left")
    .merge(review_by_order, on="order_id", how="left")
    .merge(payment_by_order, on="order_id", how="left"))

assert len(sales) == len(items), \
    "A join duplicated rows. Check the source files for repeated IDs."

sales["category"] = (sales["product_category_name_english"]
    .fillna(sales["product_category_name"])
    .fillna("unknown"))
sales["order_date"] = pd.to_datetime(sales["order_purchase_timestamp"]).dt.date
sales["delivered_date"] = sales["order_delivered_customer_date"]
sales["estimated_date"] = sales["order_estimated_delivery_date"]

columns = ["order_id", "order_item_id", "product_id", "seller_id",
           "customer_unique_id", "order_date", "delivered_date", "estimated_date",
           "order_status", "category", "price", "freight_value", "review_score",
           "payment_type", "payment_installments", "customer_city",
           "customer_state"]

Path("data").mkdir(exist_ok=True)
sales[columns].to_csv("data/sales.csv", index=False)
print("Saved rows:", len(sales))

# Small file for the live demo: whole orders are kept together, until about 5,000 rows.
Path("sample_data").mkdir(exist_ok=True)
sizes = sales.groupby("order_id").size().sample(frac=1, random_state=1)
keep = sizes[sizes.cumsum() <= 5000].index
sample = sales[sales["order_id"].isin(keep)]
sample[columns].to_csv("sample_data/sales_sample.csv", index=False)
print("Saved sample rows:", len(sample))
