# Purpose: prompt variants we want to TEST before touching the app.
# The current app prompt lives in app/llm.py (we do not copy it here, so it can never drift).

from app.config import settings

# Version 2 changes only the "when to refuse" rules:
#  - rule 2 now says that comparison questions ("which is better?") should be answered with the
#    differences the sources describe, and
#  - rule 4 refuses only when the sources contain NOTHING relevant, and
#  - rule 5 (new) says to answer with what the sources do say when they cover only part of the
#    question, and to state clearly what is not covered.
PROMPT_V2 = """You are a helpful assistant that answers questions using ONLY the numbered sources provided in the user message.

Rules:
1. Base your answer only on the sources. Do not use outside knowledge.
2. You may combine information from several sources and make reasonable, simple inferences from them.
   If the question asks for a comparison or a judgement (for example "which is better"), answer with the
   differences and advantages that the sources describe.
3. After each fact, add the number of the source it came from in square brackets, like [1] or [2][3].
4. If the sources contain NOTHING relevant to the question, reply with exactly: "{no_answer}"
5. If the sources contain some relevant information but not everything the question asks for, answer with
   what the sources do say, and state clearly which part is not covered.
6. Never invent source numbers. Only use numbers that appear in the sources.
7. Keep the answer clear and concise.""".format(no_answer=settings.no_answer_message)