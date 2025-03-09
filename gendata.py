import os
import re
import json
import time
import argparse
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from typing import List, Dict, Any


class ClaudeDatasetGenerator:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-7-sonnet-20250219",
        max_tokens: int = 20480,
        temperature: float = 0.7,
    ):
        """Initialize the Claude dataset generator with API key and model."""
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def create_batch(
        self,
        system: str,
        prompt_list: List[Dict[str, str]],
        batch: int = 1,
        start: int = 0,
    ) -> str:
        """Generate data from Claude based on a prompt.

        Args:
            prompt: The prompt to send to Claude
            prompt_id: An identifier for the prompt category
            temperature: Controls randomness (0-1)
            retry_attempts: Number of retry attempts if API call fails

        Returns:
            A dictionary with prompt_id and response (as JSON object)
        """
        requests = [
            Request(
                custom_id=prompt_data["prompt_id"] + "_" + str(i),
                params=MessageCreateParamsNonStreaming(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=[
                        {
                            "type": "text",
                            "text": system,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    messages=[{"role": "user", "content": prompt_data["prompt"]}],
                ),
            )
            for i in range(start, batch + start)
            for prompt_data in prompt_list
        ]

        msg_batch = self.client.messages.batches.create(requests=requests)

        return msg_batch.id

    def process_batch(self, batch_id: str):
        message_batch = None
        while True:
            message_batch = self.client.messages.batches.retrieve(batch_id)
            if message_batch.processing_status == "ended":
                break
            print(f"Batch {batch_id} is still processing...")
            time.sleep(20)

        data = []

        for result in self.client.messages.batches.results(batch_id):
            response_text = result.result.message.content[0].text
            prompt_id = result.custom_id

            try:
                response_json = json.loads(response_text)
                response_json["prompt_id"] = prompt_id
                data.append(response_json)
            except json.JSONDecodeError as e:
                # Check if response contains a JSON code block
                json_block_pattern = r"```(?:json)?\s*\n([\s\S]*?)```"
                json_match = re.search(json_block_pattern, response_text)

                if json_match:
                    # Extract JSON from code block
                    try:
                        json_content = json_match.group(1).strip()
                        response_json = json.loads(json_content)
                        response_json["prompt_id"] = prompt_id
                        data.append(response_json)
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON: {e}")
                        print(json_match.group(1))
                        data.append(
                            {
                                "prompt_id": prompt_id,
                                "non_json_response": json_match.group(1),
                            }
                        )
                else:
                    print(f"Error decoding JSON: {e}")
                    print(response_text)
                    data.append(
                        {
                            "prompt_id": prompt_id,
                            "non_json_response": response_text,
                        }
                    )
        return data

    def save_dataset(
        self,
        data: List[Dict[str, Any]],
        output_file: str,
    ) -> None:
        """Generate a dataset from multiple prompts and save to JSONL.

        Args:
            prompt_list: List of dictionaries with 'prompt' and 'prompt_id' keys
            output_file: Path to save the JSONL output
            temperature: Controls randomness (0-1)
            batch: Number of times to generate a response for each prompt
        """

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

        with open(output_file, "a", encoding="utf-8") as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dataset generation complete. Saved to {output_file}")


def main():
    """Main function to run the script from command line."""
    parser = argparse.ArgumentParser(description="Generate dataset using Claude API")
    parser.add_argument("--api_key", type=str, help="Anthropic API key")
    parser.add_argument(
        "--prompts_file", type=str, required=True, help="JSON file with prompts"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="claude_dataset.jsonl",
        help="Output JSONL file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-3-7-sonnet-20250219",
        help="Claude model to use",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="Temperature (0-1)"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=20480, help="Max tokens to generate"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Number of responses to generate per prompt",
    )
    parser.add_argument("--create", action="store_true", help="Create the batch")
    parser.add_argument("--batch_id", type=str, help="Batch ID to process")
    parser.add_argument("--process", action="store_true", help="Process the batch")
    parser.add_argument(
        "--start", type=int, default=0, help="Start index for batch, used for resuming"
    )

    args = parser.parse_args()

    # Get API key from args or environment variable
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "API key must be provided via --api_key or ANTHROPIC_API_KEY environment variable"
        )

    # Load prompts from file
    with open(args.prompts_file, "r", encoding="utf-8") as f:
        j = json.load(f)
        prompt_list = j["prompts"]
        system = j["system"]

    # Initialize generator and create dataset
    generator = ClaudeDatasetGenerator(
        api_key=api_key,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    if args.create:
        batch_id = generator.create_batch(
            system=system,
            prompt_list=prompt_list,
            batch=args.batch,
            start=args.start,
        )
        print(f"Batch {batch_id} created.")

    if args.process:
        if args.batch_id is None:
            if not args.create:
                raise ValueError("Batch ID must be provided to process the batch")
            else:
                args.batch_id = batch_id

        data = generator.process_batch(args.batch_id)
        generator.save_dataset(data=data, output_file=args.output_file)


if __name__ == "__main__":
    main()
