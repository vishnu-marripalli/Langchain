from pathlib import Path
import ast
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
# chat template
chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chat_history = []
# load chat history: turn each saved line like HumanMessage(content="...")
# into a real message object instead of a plain string
message_types = {'HumanMessage': HumanMessage, 'AIMessage': AIMessage}
history_file = Path(__file__).parent / 'chat_history.txt'
with open(history_file, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        call = ast.parse(line, mode='eval').body
        content = ast.literal_eval(call.keywords[0].value)
        chat_history.append(message_types[call.func.id](content=content))

print(chat_history)

# create prompt
prompt = chat_template.invoke({'chat_history':chat_history, 'query':'Where is my refund'})

print(prompt)