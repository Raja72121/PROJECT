import os
import requests
import logging
import time
from itertools import cycle

class RotatingGroqClient:
    """
    Groq API client with multi-key support, automatic rotation and robust rate-limit (429) handling.

    Usage:
        client = RotatingGroqClient("llama3-70b-8192")
        result = client.generate("Your prompt")

    Set ENV var GROQ_API_KEYS=sk-xxx,sk-yyy,sk-zzz
    """

    def __init__(self, model, timeout=30, rate_limit_retry=15):
        self.model = model
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.timeout = timeout
        self.rate_limit_retry = rate_limit_retry  # seconds to wait before retry if all keys are rate-limited

        # Load keys
        key_env = os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY", "")
        keys = [
            k.strip() for k in key_env.replace(";", ",").replace("\n", ",").replace(" ", ",").split(",") if k.strip()
        ]
        if not keys:
            raise ValueError("No GROQ_API_KEYS found (set comma-separated in .env or environment).")
        self.api_keys = keys
        self.key_cycle = cycle(self.api_keys)
        self.logger = logging.getLogger("RotatingGroqClient")
        self.session = requests.Session()
        self.logger.info(f"GroqClient: Loaded {len(self.api_keys)} key(s) for rotation.")

    def _get_headers(self, key):
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }

    def generate(self, text, temperature=0.7, system="", max_tries=None):
        """
        Generate model output, rotating through available API keys if 429 (rate-limited).
        After all keys fail, waits self.rate_limit_retry seconds and retries automatically ONCE.
        Returns "" on final failure.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": text})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature
        }

        max_tries = max_tries or len(self.api_keys)
        last_error = None
        keys_tried_this_round = set()
        n_tries = 0

        while True:  # One extra outer loop for full-keyset-retry after delay
            for _ in range(max_tries):
                api_key = next(self.key_cycle)
                keys_tried_this_round.add(api_key)
                headers = self._get_headers(api_key)
                try:
                    resp = self.session.post(
                        self.api_url, headers=headers, json=payload, timeout=self.timeout
                    )
                    if resp.status_code == 429:  # Rate-limited
                        self.logger.warning(f"GROQ (key ...{api_key[-4:]}): Rate limit 429. Rotating key.")
                        last_error = "rate_limit"
                        n_tries += 1
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    if "choices" in data and data["choices"]:
                        return data["choices"][0].get("message", {}).get("content", "")
                    else:
                        self.logger.error(f"Unexpected Groq API response: {data}")
                        return ""
                except requests.exceptions.Timeout:
                    self.logger.warning(f"GROQ (key ...{api_key[-4:]}): Timeout.")
                    last_error = "timeout"
                    n_tries += 1
                    continue
                except requests.exceptions.RequestException as e:
                    self.logger.warning(f"GROQ (key ...{api_key[-4:]}) Request error: {e}")
                    last_error = e
                    n_tries += 1
                    continue
                except Exception as e:
                    self.logger.error(f"GROQ: Unexpected exception: {e}")
                    last_error = e
                    n_tries += 1
                    continue

            # If here: all keys tried this round were rate-limited or failed. Wait, then retry one more round.
            self.logger.error(
                f"All GROQ API keys failed ({n_tries} attempts, last error: {last_error}). "
                f"Waiting {self.rate_limit_retry} seconds before retrying."
            )
            time.sleep(self.rate_limit_retry)
            keys_tried_this_round.clear()

            # Replay only one full retry after a delay, then give up
            if n_tries >= 2 * len(self.api_keys):
                self.logger.error("Giving up after two full rounds of GROQ key rotation + wait.")
                return ""

# For backward compatibility
GroqClient = RotatingGroqClient

# Test block (optional)
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = GroqClient("llama3-70b-8192")
    print(client.generate("Say hello in French."))