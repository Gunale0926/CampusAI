import os
import json
import time
import argparse
import anthropic
from tqdm import tqdm
from typing import List, Dict, Any


class ClaudeDatasetGenerator:
    def __init__(self, api_key: str, model: str = "claude-3-7-sonnet-20250219"):
        """Initialize the Claude dataset generator with API key and model."""
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate_data(
        self,
        system: str,
        prompt: str,
        prompt_id: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        retry_attempts: int = 3,
    ) -> Dict[str, Any]:
        """Generate data from Claude based on a prompt.

        Args:
            prompt: The prompt to send to Claude
            prompt_id: An identifier for the prompt category
            temperature: Controls randomness (0-1)
            max_tokens: Maximum tokens to generate in response
            retry_attempts: Number of retry attempts if API call fails

        Returns:
            A dictionary with prompt_id and response (as JSON object)
        """
        attempt = 0
        while attempt < retry_attempts:
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )

                response_text = response.content[0].text
                
                # Check if response contains a JSON code block
                json_block_pattern = r"```(?:json)?\s*\n([\s\S]*?)```"
                import re
                json_match = re.search(json_block_pattern, response_text)
                
                if json_match:
                    # Extract JSON from code block
                    try:
                        json_content = json_match.group(1).strip()
                        response_json = json.loads(json_content)
                        # Add prompt_id to the top level of the JSON object
                        response_json["prompt_id"] = prompt_id
                        return response_json
                    except json.JSONDecodeError as e:
                        print(f"failed to parse json in code block: {str(e)}")
                        print(response_text)
                        # Fall through to next attempt if JSON in code block is invalid
                
                # If no code block or invalid JSON in code block, try parsing the entire response
                try:
                    response_json = json.loads(response_text)
                    # Add prompt_id to the top level of the JSON object
                    response_json["prompt_id"] = prompt_id
                    return response_json
                except json.JSONDecodeError as e:
                    # If response is not valid JSON, create a new JSON object
                    print(f"failed to parse json in code block: {str(e)}")
                    print(response_text)
                    return {
                        "prompt_id": prompt_id,
                        "text": response_text,
                    }

            except Exception as e:
                attempt += 1
                print(f"Error on attempt {attempt}: {str(e)}")
                if attempt < retry_attempts:
                    backoff_time = 2**attempt  # Exponential backoff
                    print(f"Retrying in {backoff_time} seconds...")
                    time.sleep(backoff_time)
                else:
                    print(f"Failed after {retry_attempts} attempts.")
                    return {
                        "prompt_id": prompt_id,
                        "error": f"ERROR: {str(e)}",
                    }

    def generate_dataset(
        self,
        system: str,
        prompt_list: List[Dict[str, str]],
        output_file: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        epoch: int = 1,
    ) -> None:
        """Generate a dataset from multiple prompts and save to JSONL.

        Args:
            prompt_list: List of dictionaries with 'prompt' and 'prompt_id' keys
            output_file: Path to save the JSONL output
            temperature: Controls randomness (0-1)
            max_tokens: Maximum tokens to generate in response
            epoch: Number of times to generate a response for each prompt
        """
        results = []

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

        # Calculate total number of generations
        total_generations = len(prompt_list) * epoch
        
        # Create a single progress bar for all generations
        progress_bar = tqdm(total=total_generations, desc="Generating dataset")
        
        # Generate data for each prompt
        for prompt_data in prompt_list:
            prompt = prompt_data["prompt"]
            prompt_id = prompt_data["prompt_id"]
            
            # Generate 'epoch' number of responses for the same prompt
            for i in range(epoch):
                # Add an epoch_id to differentiate between multiple responses for the same prompt
                current_prompt_id = f"{prompt_id}_{i}" if epoch > 1 else prompt_id
                
                result = self.generate_data(
                    system=system,
                    prompt=prompt,
                    prompt_id=current_prompt_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                results.append(result)

                # Write to file immediately after each generation to avoid data loss
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                
                # Update progress bar
                progress_bar.update(1)
                
                # Sleep briefly to avoid rate limiting
                time.sleep(0.5)
        
        # Close progress bar
        progress_bar.close()

        print(f"Dataset generation complete. Saved to {output_file}")
        return results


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
        "--temperature", type=float, default=0.7, help="Temperature (0-1)"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=20480, help="Max tokens to generate"
    )
    parser.add_argument(
        "--epoch", type=int, default=1, help="Number of responses to generate per prompt"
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
    generator = ClaudeDatasetGenerator(api_key=api_key, model=args.model)
    generator.generate_dataset(
        system=system,
        prompt_list=prompt_list,
        output_file=args.output_file,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        epoch=args.epoch,
    )


if __name__ == "__main__":
    main()
