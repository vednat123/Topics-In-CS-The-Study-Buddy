"""
Telemetry Module - Logs requests with timestamp, pathway, latency, and tokens
"""

import os
import json
from datetime import datetime
from pathlib import Path


class TelemetryLogger:
    """Logs request telemetry to a JSON file."""
    
    def __init__(self, log_file: str = None):
        if log_file is None:
            log_dir = Path(__file__).parent / "logs"
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / "telemetry.json"
        
        self.log_file = Path(log_file)
        
        # Initialize log file if it doesn't exist
        if not self.log_file.exists():
            self._write_logs([])
    
    def _read_logs(self) -> list:
        """Read existing logs from file."""
        try:
            with open(self.log_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []
    
    def _write_logs(self, logs: list):
        """Write logs to file."""
        with open(self.log_file, "w") as f:
            json.dump(logs, f, indent=2)
    
    def log(
        self,
        pathway: str,
        latency_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        success: bool = True,
        error: str = None,
        cost_usd: float = None
    ):
        """Log a single request."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "pathway": pathway,  # "rag", "none", or "blocked"
            "latency_ms": round(latency_ms, 2),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_total": tokens_in + tokens_out,
            "success": success,
            "cost_usd": cost_usd  # None for Ollama (free)
        }
        
        if error:
            entry["error"] = error
        
        logs = self._read_logs()
        logs.append(entry)
        self._write_logs(logs)
        
        # Print to console as well
        status = "✓" if success else "✗"
        print(f"[{status}] {pathway} | {latency_ms:.0f}ms | {tokens_in}→{tokens_out} tokens")
    
    def get_recent(self, limit: int = 50) -> list:
        """Get recent log entries."""
        logs = self._read_logs()
        return logs[-limit:]
    
    def get_stats(self) -> dict:
        """Get aggregate statistics."""
        logs = self._read_logs()
        
        if not logs:
            return {
                "total_requests": 0,
                "success_rate": 0,
                "avg_latency_ms": 0,
                "total_tokens": 0,
                "pathway_breakdown": {}
            }
        
        successful = [l for l in logs if l.get("success", False)]
        
        pathways = {}
        for log in logs:
            p = log.get("pathway", "unknown")
            pathways[p] = pathways.get(p, 0) + 1
        
        latencies = [l["latency_ms"] for l in logs if "latency_ms" in l]
        tokens = [l.get("tokens_total", 0) for l in logs]
        
        return {
            "total_requests": len(logs),
            "success_rate": len(successful) / len(logs) * 100 if logs else 0,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "total_tokens": sum(tokens),
            "pathway_breakdown": pathways
        }
    
    def clear(self):
        """Clear all logs."""
        self._write_logs([])


# Convenience function for quick logging
_default_logger = None

def get_logger() -> TelemetryLogger:
    """Get the default telemetry logger."""
    global _default_logger
    if _default_logger is None:
        _default_logger = TelemetryLogger()
    return _default_logger
