# hands on: first func calling

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing..")

client = genai.Client(api_key=api_key)

## create a function

employees = {
    'ridwan':10,
    'hasan':5,
    'budi':7
}

def get_leave_balance(employee_name:str):
    return {
        'employee_name':employee_name,
        'leave_balance':employees.get(employee_name)
    }

get_leave_balance("budi")

## define tool schema

leave_tool = {
    'type':'function', #jenis tool yg mo dipake
    'name':'get_leave_balance', #nama funcnya
    'description':'get the remaining annual leave days of an employee', #explain kgunaan fungsi ke LLM
    'parameters': { #argument yg diterima sama si func
        'type':'object',
        'properties': { #definsi stiap argumentnya
            'employee_name': {
                'type':'string',
                'description':'the name of employee'
            }
        },
        'required':['employee_name'] #argument yg kudu ada
    }
}

## give toolnya ke LLM

MODEL = "gemini-3.1-flash-lite"

response = client.interactions.create(
    model=MODEL,
    input='How many remaining leave days does ridwan have?',
    tools=[leave_tool]
)

### inspect the response
# for step in response.steps:
#     print(step.type) 
# ntar dia bakalan thought->terus func call


for step in response.steps:
    if step.type == 'function_call':
        print('function',step.name)
        print('arguments',step.arguments)
        print('call id',step.id)
# skrang llm udah bisa: mahami pertanyaan user, milih func yg relevan, ekstrak nama ridwan as a arg function

## Sekarang baru, EXEC THE FUNCTION

### yg ngelakuin si pitonnya
tool_results = []

for step in response.steps:
    if step.type == 'function_call':
        if step.name == 'get_leave_balance': 
            result = get_leave_balance(**step.arguments) # ini cm dictionary unpacking -> argumentsnya tadi kan {'emp name':'ridwan'}
            print('Tool output:',result)

            tool_results.append({
                'type':'function_result',
                'name':step.name,
                'call_id':step.id,
                'result':result
            })

## return the tool out ke LLM
if tool_results:

    final_response = client.interactions.create(
        model=MODEL,
        input=tool_results,
        previous_interaction_id=response.id
    )

    print(final_response.output_text)

else:
    print(response.output_text)