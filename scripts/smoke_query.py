import os

import httpx


BASE_URL = os.getenv("CEPHALON_TEST_BASE_URL", "http://127.0.0.1:8765")
MODEL = os.getenv("CEPHALON_TEST_MODEL", "External llama.cpp server")


def main():
    print("\nQuerying: 'Tell me about the 4-7-8 method.'")
    with httpx.stream(
        "POST",
        f"{BASE_URL}/query",
        headers={"Authorization": "Bearer " + os.environ["CEPHALON_API_TOKEN"]},
        trust_env=False,
        json={"prompt": "Tell me about the 4-7-8 method.", "history": [], "model": MODEL},
        timeout=180,
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_text():
            print(chunk, end="", flush=True)


if __name__ == "__main__":
    main()
