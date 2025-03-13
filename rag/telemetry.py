import json
import logging
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


@dataclass
class TelemetryEvent:
    """
    Represents a single telemetry event for prompt logging.
    """

    event_id: str
    timestamp: str
    user_id: str
    event_type: str
    query: str
    prompt: str
    context_length: int
    system_prompt_used: bool
    num_context_chunks: int
    metadata: Dict[str, Any]


class TelemetryLogger:
    """
    Handles logging of telemetry events including prompt tracking.
    """

    def __init__(self, base_dir: str = "data/telemetry"):
        self.base_dir = Path(base_dir)
        self.logs_dir = self.base_dir / "logs"
        self.prompts_dir = self.base_dir / "prompts"

        # Create directory structure
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self._setup_logging()

    def _setup_logging(self):
        """Configure the logging system."""
        log_file = self.logs_dir / "telemetry.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )
        self.logger = logging.getLogger("Telemetry")

    def _get_current_prompt_file(self) -> Path:
        """Get the current prompt file based on date."""
        current_date = datetime.now().strftime("%Y-%m-%d")
        return self.prompts_dir / f"prompts_{current_date}.jsonl"

    def log_prompt(
        self,
        user_id: str,
        query: str,
        prompt: str,
        context: Optional[str] = None,
        system_prompt: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Log a prompt event with relevant metadata.

        Args:
            user_id: Unique identifier for the user
            query: Original user query
            prompt: Full prompt sent to the model
            context: Retrieved context used in the prompt (optional)
            system_prompt: Whether system prompt was included
            metadata: Additional metadata to log (optional)
        """
        try:
            # Create telemetry event
            event = TelemetryEvent(
                event_id=str(uuid.uuid4()),
                timestamp=datetime.now().isoformat(),
                user_id=user_id,
                event_type="prompt",
                query=query,
                prompt=prompt,
                context_length=len(context) if context else 0,
                system_prompt_used=system_prompt,
                num_context_chunks=len(context.split("\n\n")) if context else 0,
                metadata=metadata or {},
            )

            # Write to JSONL file
            prompt_file = self._get_current_prompt_file()
            with open(prompt_file, "a") as f:
                json.dump(asdict(event), f)
                f.write("\n")

            # Log the event
            self.logger.info(f"Logged prompt event {event.event_id} for user {user_id}")

        except Exception as e:
            self.logger.error(f"Error logging prompt: {str(e)}")
            raise

    def get_prompts_for_user(
        self, user_id: str, start_date: Optional[str] = None
    ) -> list:
        """
        Retrieve all prompts for a specific user, optionally filtered by start date.

        Args:
            user_id: User ID to filter by
            start_date: Optional start date in YYYY-MM-DD format

        Returns:
            List of prompt events for the user
        """
        prompts = []
        try:
            for prompt_file in self.prompts_dir.glob("prompts_*.jsonl"):
                # Skip files before start_date if specified
                if start_date:
                    parts = prompt_file.stem.split("_")
                    if len(parts) >= 2:
                        file_date = parts[1]
                        if file_date < start_date:
                            continue
                    else:
                        self.logger.warning(f"Skipping file with unexpected name format: {prompt_file.name}")
                        continue

                with open(prompt_file, "r") as f:
                    for line in f:
                        event = json.loads(line)
                        if event["user_id"] == user_id:
                            prompts.append(event)

            return prompts

        except Exception as e:
            self.logger.error(f"Error retrieving prompts: {str(e)}")
            return []

    def get_prompt_stats(self, start_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate statistics about prompt usage.

        Args:
            start_date: Optional start date in YYYY-MM-DD format

        Returns:
            Dictionary containing various prompt statistics
        """
        stats = {
            "total_prompts": 0,
            "unique_users": set(),
            "avg_context_length": 0,
            "system_prompt_usage": 0,
            "prompts_by_date": {},
        }

        try:
            total_context_length = 0

            for prompt_file in self.prompts_dir.glob("prompts_*.jsonl"):
                # Skip files before start_date if specified
                if start_date:
                    parts = prompt_file.stem.split("_")
                    if len(parts) >= 2:
                        file_date = parts[1]
                        if file_date < start_date:
                            continue
                    else:
                        self.logger.warning(f"Skipping file with unexpected name format: {prompt_file.name}")
                        continue

                with open(prompt_file, "r") as f:
                    for line in f:
                        event = json.loads(line)
                        stats["total_prompts"] += 1
                        stats["unique_users"].add(event["user_id"])
                        total_context_length += event["context_length"]
                        if event["system_prompt_used"]:
                            stats["system_prompt_usage"] += 1

                        # Track prompts by date
                        date = event["timestamp"].split("T")[0]
                        stats["prompts_by_date"][date] = (
                            stats["prompts_by_date"].get(date, 0) + 1
                        )

            # Calculate averages and convert sets to counts
            if stats["total_prompts"] > 0:
                stats["avg_context_length"] = (
                    total_context_length / stats["total_prompts"]
                )
            stats["unique_users"] = len(stats["unique_users"])

            return stats

        except Exception as e:
            self.logger.error(f"Error generating stats: {str(e)}")
            return stats
