from pathlib import Path
import pandas as pd

folder = Path.home() / "Downloads" / "E-commerce data"

def load(name):
    return pd.read_csv(folder / f"{name}.csv")

items = load("olist_order_items_dataset")
orders = load("olist_orders_dataset")
products = load("olist_products_dataset")
customers = load("olist_customers_dataset")
names = load("product_category_name_translation")

# join the tables using their shared ID columns
sales = (items
    .merge(orders, on="order_id", how="left")
    .merge(products, on="product_id", how="left")
    .merge(names, on="product_category_name", how="left")
    .merge(customers, on="customer_id", how="left"))

sales["category"] = (sales["product_category_name_english"]
    .fillna(sales["product_category_name"])
    .fillna("unknown"))
sales["order_date"] = pd.to_datetime(sales["order_purchase_timestamp"]).dt.date

columns = ["order_id", "order_item_id", "product_id", "order_date",
           "order_status", "category", "price", "freight_value",
           "customer_city", "customer_state"]

Path("data").mkdir(exist_ok=True)
sales[columns].to_csv("data/sales.csv", index=False)
print("Saved rows:", len(sales))
