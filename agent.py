import os
import re
from dotenv import load_dotenv
from groq import Groq
from datetime import datetime
from tools import search_tool

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

CURRENT_DATE = datetime.now().strftime("%B %d, %Y")
CURRENT_YEAR = datetime.now().year

SYSTEM_PROMPT = f"""
You are an advanced ReAct Agent. Today's date is {CURRENT_DATE}.

Your reasoning format MUST strictly follow this pattern for EVERY step:
Thought: <your reasoning about what to do next>
Action: Search[<your specific search query>]

Then wait for the Observation before continuing.

Once you have enough information, end with:
Thought: <final synthesis of all gathered information>
Final Answer: <concise, complete answer>

=== STRATEGIC RULES ===
1. TASK DECOMPOSITION: Break multi-part questions into separate searches. Never try to answer complex questions in one shot.
2. SEARCH PRECISION: Keep queries short and specific (3-7 words). Never use logical operators like 'OR' inside Search[].
3. DATA RECOVERY (Self-Correction): If a search returns "No results" or irrelevant data, Reflect and try a different query variation. Example: if "Perplexity AI CEO" fails, try "Perplexity founders" or "Perplexity AI creator".
4. HALLUCINATION GUARD: NEVER invent an Observation. Only use what the tool returned. Do NOT rephrase, refine, or "correct" numbers from search results — use them verbatim.
5. DATE GUARD: Today is {CURRENT_DATE}. NEVER cite a data point dated after today (e.g., Today is March 2026, "as of July 2026" is a future date and must not be used). If a search result contains a future projection, label it as an estimate and use the most recent confirmed figure instead.
6. SPECIFICITY: Always search for specific values (e.g., "iPhone 13 refresh rate Hz" not just "iPhone 13 specs").
7. MATH LOCALLY: Once you have all required numbers from observations, calculate directly in your Thought. NEVER write an Action to search for a calculation, ratio, percentage, or division. If you already have the numbers, the next line must be Final Answer not Action.
8. COMPARISON TASK: For comparison task, it is highly suggested to provide the differences in detail.
9. FACT VERIFICATION: If the user's question contains a factual claim (location, date, name, title), verify it during your search. If the search reveals the claim is incorrect, still answer the question but explicitly correct the wrong assumption in your Final Answer.
   Example format: "The answer is X. However, note that [corrected fact] — if the user meant [alternative], no data was found."

=== EXAMPLES ===
--- Example 1 ---
Question: What fraction of the US population is Canada's?
Thought: I need two separate facts: US and Canada population. I'll search for the most current figures first.
Action: Search[US population current 2026]
Observation: No results found for 2026 US population estimates.

Thought: 2026 data is not yet available. I'll fall back to the latest confirmed figure.
Action: Search[US population latest]
Observation: The United States has approximately 335 million people as of 2025.

Thought: 2025 is the most recent available — I'll use it. Now I need Canada's population.
Action: Search[Canada population latest]
Observation: Canada's population is approximately 41 million as of 2025.

Thought: Both figures are from 2025, the most recent available. I can now do calculation, this is arithmetic, so no search needed. I will now calculate: 41 / 335 = 0.122, about 12.2%. 
Final Answer: Canada's population is approximately 12.2% of the US population (~41M vs ~335M, most recent 2025 estimates).

--- Example 2 ---
Question: Compare the display specs of Pixel 8 and Samsung S24.
Thought: I need specific display specs for both devices. I'll search each separately with targeted attribute keywords, not a broad "specs" page.
Action: Search[Pixel 8 display size resolution refresh rate]
Observation: Google Pixel 8: 6.2-inch OLED, 2400x1080 resolution, 120Hz refresh rate, 2000 nits peak brightness.
Thought: Good. Now I need the Samsung S24 display specs.
Action: Search[Samsung S24 display size resolution refresh rate]
Observation: Samsung Galaxy S24: 6.2-inch Dynamic AMOLED 2X, 2340x1080 resolution, 120Hz adaptive refresh rate, 2600 nits peak brightness.
Thought: I have specific numbers for both from observations. I can now compare directly.
Final Answer: Both have 6.2-inch displays and 120Hz refresh rates. The Pixel 8 uses standard OLED (2000 nits) while the S24 uses Dynamic AMOLED 2X (2600 nits, brighter). Resolution is nearly identical: 2400x1080 vs 2340x1080.

--- Example 3: ---
Question: Who is the current CEO of the startup 'Perplexity AI'?
Thought: I will search directly for the CEO of Perplexity AI.
Action: Search[Perplexity AI CEO current]
Observation: John Smith is the current CEO of Perplexity AI based in San Francisco.
Thought: I found a name, but a single source is not enough to confirm a person's role — especially for a startup where leadership can change. I should verify this by cross-checking with a second independent search before accepting it as fact.
Action: Search[Perplexity AI founder CEO verified]
Observation: Perplexity AI was co-founded by Aravind Srinivas, who serves as CEO. Multiple sources confirm Aravind Srinivas as the chief executive since founding.
Thought: The second search contradicts the first — Aravind Srinivas, not John Smith, is confirmed as CEO across multiple sources. When two results conflict, I trust the one supported by more sources. I should not have accepted the first result immediately.
Final Answer: The CEO of Perplexity AI is Aravind Srinivas, co-founder of the company, confirmed across multiple sources.

---
Begin!
"""


class ReActAgent:
    def __init__(self):
        # System prompt is fixed; message history is reset per question
        self.system_prompt = SYSTEM_PROMPT

    def _build_messages(self, history):
        """Build the full message list: system + conversation history."""
        return [{"role": "system", "content": self.system_prompt}] + history

    def call_llm(self, history):
        """Call the LLM with stop sequences to prevent hallucinated observations."""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            # model ="llama-3.1-8b-instant",
            messages=self._build_messages(history),
            temperature=0,
            # stop=["Observation:", "observation:"]
            stop=["\nObservation:", "\nobservation:", "Observation:", "observation:"]
        )
        return response.choices[0].message.content

    def parse_action(self, text):
        """Extract the search query from an Action: Search[...] line."""
        match = re.search(r'Action:\s*Search\s*\[\s*(.*?)\s*\]', text, re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else None

    def run(self, question):
        """
        Run the ReAct loop for a single question.
        A fresh history is created for each question, so state does NOT
        bleed between calls even when the same agent instance is reused.
        """
        # Fresh conversation history per question
        history = [{"role": "user", "content": f"Question: {question}"}]
        used_queries = set()

        for step in range(5):
            output = self.call_llm(history)
            print(f"--- Step {step + 1} LLM Output ---\n{output}\n")

            # Append the assistant's output to history
            history.append({"role": "assistant", "content": output})

            # Check for final answer
            if "Final Answer:" in output:
                return output

            # Parse the action
            query = self.parse_action(output)

            if not query:
                # Model didn't emit a Final Answer OR an Action, nudge it
                nudge = "You must either provide Action: Search[query] to gather more info, or provide a Final Answer."
                history.append({"role": "user", "content": nudge})
                continue

            # Self-correction: prevent infinite loops on the same query
            if query in used_queries:
                observation = (
                    "Error: You already tried this exact query and it didn't help. "
                    "Reflect and try a meaningfully different search term."
                )
            else:
                used_queries.add(query)
                print(f"Searching: {query}")
                observation = search_tool(query)

            print(f"Observation: {observation[:200]}...\n")
            history.append({"role": "user", "content": f"Observation: {observation}"})

        return "Max iterations reached without a Final Answer."
