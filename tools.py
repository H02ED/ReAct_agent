import os
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def search_tool(query: str):
    try:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=3
        )

        results = []
        for r in response["results"]:
            results.append(r["content"][:300])  # trim to save tokens

        return "\n".join(results)

    except Exception as e:
        return f"Error: {str(e)}"