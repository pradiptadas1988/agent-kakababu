from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import tool_call
from langsmith import traceable

load_dotenv()

MODEL = "qwen3:1.7b"
PROVIDER = "ollama"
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
    llm = init_chat_model(f"{PROVIDER}:{MODEL}", temperature = 0)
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

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\n--- Iteration {iteration}---")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"final message: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call — force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("hello langchain agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of apple after applying bronze discount?")
    