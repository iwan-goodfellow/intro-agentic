import os
import json
from google import genai
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')

client = genai.Client(api_key=api_key)

# Multiple tools and dynamic tool selection
# -> ini sbnernya answer gimana klo LLM punya banyak tools, terus dia milih yang dipake gimana?


# misal masalah perusahaan, klo kmaren kita as simple cuma punya 1 func ttg sisa cuti
# nah di case ini ada banyak misal func show gaji, func sisa cuti, func show policies, nah klo user/client tnya si LLM bisa milih funcnya
# bisa ditulis => T = {t1,t2,t3,⊘}
# model generate decision based in user query & tool schemas


# corporate databasenya
employees = {
    "Ahmad": {
        "leave_balance": 12,
        "salary": 8_500_000
    },
    "Hasan": {
        "leave_balance": 8,
        "salary": 10_000_000
    },
    "Ali": {
        "leave_balance": 5,
        "salary": 12_000_000
    }
}

policies = {
    "leave": "Employees receive 12 annual leave days.",
    "remote": "Employees can work remotely 3 days per week.",
    "overtime": "Overtime requires manager approval."
}

# create three functions
def get_leave_balance(employee_name:str):
    employee = employees.get(employee_name,{})

    return {
        'employee':employee_name,
        'leave_balance':employee.get('leave_balance')
    }

def get_salary(employee_name:str):
    employee = employees.get(employee_name,{})

    return {
        'employee':employee_name,
        'salary':employee.get('salary')
    }

def get_policy(topic:str):
    return {
        'topic':topic,
        'policy':policies.get(topic,'Policy Not Found')
    }

# define multiple schema
tools = [
    {
        "type": "function",
        "name": "get_leave_balance",
        "description": "Get remaining annual leave days of an employee.",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {"type": "string"}
            },
            "required": ["employee_name"]
        }
    },
    {
        "type": "function",
        "name": "get_salary",
        "description": "Get the monthly salary of an employee in IDR.",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {"type": "string"}
            },
            "required": ["employee_name"]
        }
    },
    {
        "type": "function",
        "name": "get_policy",
        "description": "Retrieve company policy about a specific topic.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["leave", "remote", "overtime"] # ini define pilihan argument yg bisa di schema
                }
            },
            "required": ["topic"]
        }
    }
]

# kita disini ga make if else kek kmaren if.step.name == ... tapi lsg pake FUNCTION REGISTRY

FUNCTION_REGISTRY = {
    "get_leave_balance": get_leave_balance,
    "get_salary": get_salary,
    "get_policy": get_policy
}
# kan di python function itu first-class obj jadi bisa disimpen di variabel, deict, atau dijadiin argument

prompt = "what is ridwan monthly salary"

response = client.interactions.create(
    model='gemini-3.1-flash-lite',
    input=prompt,
    tools=tools
)

# for step in response.steps:
#     if step.type == 'function_call':
#         print('selected tool',step.name)
#         print('arguments',step.arguments)


#dynamic function execution
tool_results = []

for step in response.steps:

    if step.type == "function_call":

        function_name = step.name
        arguments = step.arguments or {}

        if function_name not in FUNCTION_REGISTRY:
            result = {"error": "Unknown tool"}

        else:
            function = FUNCTION_REGISTRY[function_name]
            result = function(**arguments)

        print("Tool:", function_name)
        print("Result:", result)

        tool_results.append({
            "type": "function_result",
            "name": function_name,
            "call_id": step.id,
            "result": [
                {
                    "type": "text",
                    "text": json.dumps(result)
                }
            ]
        })

#return result to LLM
if tool_results:

    final_response = client.interactions.create(
        model='gemini-3.1-flash-lite',
        input=tool_results,
        previous_interaction_id=response.id,
        tools=tools
    )

    print(final_response.output_text)

else:
    print(response.output_text)



# BTW, update function buat assistant (if we change prompt too often)
def run_assistant(prompt, verbose=True):

    response = client.interactions.create(
        model='gemini-3.1-flash-lite',
        input=prompt,
        tools=tools
    )

    tool_results = []

    for step in response.steps:

        if step.type != "function_call":
            continue

        name = step.name
        arguments = step.arguments or {}

        if verbose:
            print(f"[Tool selected] {name}")
            print(f"[Arguments] {arguments}")

        if name not in FUNCTION_REGISTRY:
            result = {"error": "Unknown tool"}
        else:
            result = FUNCTION_REGISTRY[name](**arguments)

        if verbose:
            print(f"[Tool output] {result}")

        tool_results.append({
            "type": "function_result",
            "name": name,
            "call_id": step.id,
            "result": [
                {
                    "type": "text",
                    "text": json.dumps(result)
                }
            ]
        })

    if not tool_results:
        return response.output_text

    final_response = client.interactions.create(
        model='gemini-3.1-flash-lite',
        input=tool_results,
        previous_interaction_id=response.id,
        tools=tools
    )

    return final_response.output_text

# multilingual validate

test_cases = [
    "How many leave days does Hasan have?",
    "Berapa sisa cuti Hasan?",
    "Hasan masih punya berapa leave days?",
    "What is Ahmad's monthly salary?",
    "Berapa gaji Ahmad?",
    "Apa kebijakan perusahaan terkait kerja remote?",
    "What is JAKARTA?"
]

for i, prompt in enumerate(test_cases, 1):

    print(f"\n{'=' * 50}")
    print(f"Experiment {i}")
    print(f"Prompt: {prompt}\n")

    answer = run_assistant(prompt)

    print(f"Answer: {answer}")