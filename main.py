import re
from agent import ReActAgent

# For question manually input by user
if __name__ == "__main__":
    agent = ReActAgent()
    print("ReAct Agent ready. Type 'exit' or 'quit' to stop.\n")
    
    while True:
        question = input("Ask a question: ").strip()

        if not question:
            continue

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        answer = agent.run(question)

        # Print only the Final Answer
        for line in answer.splitlines():
            if line.startswith("FINAL ANSWER:"):
                print("\n" + line + "\n")
                break
        else:
            print("\n" + answer + "\n")


# For fixed quetion 
# if __name__ == "__main__":
#     agent = ReActAgent()

#     questions = [
#         "What fraction of Japan's population is Taiwan's population as of 2025?",
#         "Compare the main display specs of iPhone 15 and Samsung S24.",
#         "Who is the CEO of the startup 'Morphic AI' search?"
#         # "Who is the principal of national central university in kaohsiung, taiwan?",
#         # "Who is the president of national central university in kaohsiung, taiwan?",
#         # "Who is the president of national zhongyang university in taiwan?",
#         # "Where is the location of national zhongyang university in taiwan?",
#     ]

#     for q in questions:
#         print("\n============================")
#         print("QUESTION:", q)
#         print("============================")
#         answer = agent.run(q)
#         for line in answer.splitlines():
#             if re.search(r'\*{0,2}Final Answer\*{0,2}:?', line, re.IGNORECASE):
#                 print("\n" + line + "\n")
#                 break