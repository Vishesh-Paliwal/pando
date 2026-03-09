"""
Test: file_search as native Gemini tool through Portkey (Attempt 1 style).
"""
import json
import os
from dotenv import load_dotenv
from portkey_ai import Portkey

load_dotenv()

portkey = Portkey(
    api_key=os.environ["PORTKEY_API_KEY"],
    strict_open_ai_compliance=False,
)

# Get store name
from config import get_client
client = get_client()
from store_manager import list_stores
stores = list_stores(client)

if not stores:
    print("No stores found.")
    exit(1)

store_name = stores[0].name
print(f"Using store: {store_name}")
print(f"Display name: {getattr(stores[0], 'display_name', 'N/A')}")
print("---")

question = "What are the main advantages of using microsystems (microbioreactors) over conventional shake flasks and tubes for cell culture experiments?"

print("\n=== Portkey with file_search tool (function style) ===")
try:
    response = portkey.chat.completions.create(
        model=os.environ["PORTKEY_MODEL"],
        messages=[
            {"role": "system", "content": "You are a biology reference assistant. Answer using the retrieved content only."},
            {"role": "user", "content": question},
        ],
        tools=[{
            "type": "function",
            "function": {
                "name": "file_search",
                "parameters": {
                    "file_search_store_names": [store_name],
                }
            }
        }],
        max_tokens=1024,
    )
    print("SUCCESS!")
    print(f"\n--- Response text ---")
    content = response.choices[0].message.content
    print(content if content else "(no content)")

    print(f"\n--- Tool calls ---")
    tool_calls = response.choices[0].message.tool_calls
    print(tool_calls if tool_calls else "(none)")

    print(f"\n--- Usage ---")
    print(response.usage)

    print(f"\n--- Full response (raw) ---")
    print(json.dumps(response.model_dump(), indent=2, default=str))

except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
