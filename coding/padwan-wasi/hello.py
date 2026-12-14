import argparse
import os
import shutil  # Bundle the module argparse imports lazily.
import sys

from componentize_py_types import Err
from padwan_ai import OpenAIClient
from padwan_ai.errors import LLMError, TooManyRequestsError
from wit_world import exports


class Run(exports.Run):
    async def run(self) -> None:
        parser = argparse.ArgumentParser(description="Send a prompt to the local model.")
        parser.add_argument("--prompt", default="こんにちはと言って", help="Prompt to send")
        args = parser.parse_args()

        base_url = os.environ.get("PADWAN_BASE_URL", "http://127.0.0.1:11434/v1")
        model = os.environ.get("PADWAN_MODEL", "gemma4:e4b")
        try:
            async with OpenAIClient(model=model, base_url=base_url) as client:
                reply, _ = await client.complete_chat([
                    {"role": "user", "content": args.prompt}
                ])
                print(reply["content"])
        except (LLMError, TooManyRequestsError) as error:
            print(error, file=sys.stderr)
            raise Err(None) from None
