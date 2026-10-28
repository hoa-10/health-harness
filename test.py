from openai import OpenAI
import time 

client = OpenAI(
    base_url="http://localhost:20128/v1",
    api_key="sk-31e1abeb116a479e-kpq7jq-170ec2b6"
)


MODEL = "gh/gpt-4.1"

messages = [
    {
        "role": "user",
        "content": (
            "Explain the Transformer architecture in detail, "
            "including self-attention, multi-head attention, "
            "positional encoding, and feed-forward networks."
        )
    }
]

print(f"Model: {MODEL}")
print("Starting inference...\n")

start = time.perf_counter()
first_token_time = None
output = []

try:
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=1024,
        stream=True,
        stream_options={"include_usage": True}
    )

    usage = None

    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            if first_token_time is None:
                first_token_time = time.perf_counter()

            print(content, end="", flush=True)
            output.append(content)

    end = time.perf_counter()

    total_time = end - start

    print("\n\n" + "=" * 45)
    print("INFERENCE BENCHMARK")
    print("=" * 45)

    print(f"Model: {MODEL}")
    print(f"Total time: {total_time:.2f} s")

    if first_token_time is not None:
        ttft = first_token_time - start
        generation_time = end - first_token_time

        print(f"TTFT: {ttft:.2f} s")
        print(f"Generation time: {generation_time:.2f} s")

        if usage:
            print(f"Input tokens: {usage.prompt_tokens}")
            print(f"Output tokens: {usage.completion_tokens}")

            if generation_time > 0:
                speed = usage.completion_tokens / generation_time
                print(f"Generation speed: {speed:.2f} tokens/s")
        else:
            print("Token usage: Not provided by API")
    else:
        print("No content tokens received.")

except Exception as e:
    print(f"\nInference error: {e}")