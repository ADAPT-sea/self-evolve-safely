
BASE_URL = "your/url/here"
MODEL = "your/model/name/here"
API_KEY = "EMPTY"

def get_api_config(model_name=MODEL):
    return {
        "api_url": BASE_URL,
        "base_url": BASE_URL,
        "model": model_name,
        "api_key": API_KEY,
        "auth_type": "api_key",
        "api_type": "openai"
    }
