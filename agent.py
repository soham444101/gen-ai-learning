# from dotenv import load_dotenv

# from langchain.agents import create_agent
# from langchain.agents.middleware import ModelCallLimitMiddleware
# from langchain.tools import tool
# from langgraph.checkpoint.memory import InMemorySaver

# load_dotenv()


# @tool
# def get_product(product: str) -> str:
#     """Get product price."""
#     return f"{product} costs 50000 INR"


# agent = create_agent(
#     model="google_genai:gemini-3.5-flash-lite",
#     tools=[get_product],
#     checkpointer=InMemorySaver(),
#     middleware=[
#         ModelCallLimitMiddleware(
#             thread_limit=10,# Handle one conversation model call for one agent.
#             run_limit=3, # Handle model call in the one invoke
#             exit_behavior="end"
#         )
#     ]
# )
# print("Agent created",agent);
# config = {
#     "configurable": {
#         "thread_id": "101"
#     }
# }

# while True:  
#     print("While loop call for Input");
#     user_input = input("You: ")
 
#     if user_input == "exit":
#         break

#     result = agent.invoke(
#         {
#             "messages": [
#                 {
#                     "role": "user",
#                     "content": user_input
#                 }
#             ]
#         },
#         config=config
#     )

#     print("AI:", result["messages"][-1].content)

#     print("State:", agent.get_state(config).values)

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


@tool
def get_product(product: str) -> str:
    """Get the price of a product."""
    print(f"Executing get_product: {product}")

    return f"{product} costs 50000 INR"


@tool
def check_stock(product: str) -> str:
    """Check product availability."""
    print(f"Executing check_stock: {product}")

    return f"{product} is available"


agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[get_product, check_stock],
    checkpointer=InMemorySaver(),
    middleware=[
        ToolCallLimitMiddleware(
            tool_name="get_product",
            thread_limit=5,
            run_limit=2,
            exit_behavior="continue"
        )
    ]
)

config = {
    "configurable": {
        "thread_id": "101"
    }
}

while True:
    user_input = input("You: ")

    if user_input.strip().lower() == "exit":
        break

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_input
                }
            ]
        },
        config=config
    )

    print("AI:", result["messages"][-1].content)

    print("State:", agent.get_state(config).values)