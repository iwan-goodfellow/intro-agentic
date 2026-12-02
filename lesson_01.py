# load the API key

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing..")

# cek model yg avail
# for model in client.models.list():
#     print(model.name)

# connect to gemini
client = genai.Client(api_key=api_key) 
# genai.Client() <- ini cara kita buat object, api_key <- ini buat authnya, client <- pintu komunikasi antara py dan gemini
print('successfully initialized gemini client')

# send 1st prompt
response = client.interactions.create(
    model='gemini-3.1-flash-lite',
    input='Explain what an Atom is in kindergarten terms'
)

print(response.output_text)

