from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

load_dotenv()

MODEL = "qwen3:1.7b"
MAX_ITERATIONS = 10

# --- Tools (LangChain @tool decorator) ---

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f">>> Executing tool: get_product_price for product = {product})")
    product_prices = {
        "apple": 10,
        "banana": 20,
        "cherry": 30,
    }
    return product_prices.get(product, 0)

@tool
def get_product_discount(product_price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f">>> Executing tool: get_product_discount for discount_tier = {discount_tier})")
    discount_tiers = {
        "bronze": 5,
        "silver": 12,
        "gold": 23,
    }
    discount = discount_tiers.get(discount_tier, 0)
    return round(product_price * (1 - discount / 100), 2)
    

    