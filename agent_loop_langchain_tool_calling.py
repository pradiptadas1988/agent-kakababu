from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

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

@traceable(name="Langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, get_product_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature = 0)
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Question: {question}")
    print("-" *80)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]

if __name__ == "__main__":
    print("hello langchain agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of banana after applying silver discount?")
    