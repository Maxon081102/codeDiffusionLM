#!/usr/bin/env python3

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

try:
    import aiohttp
    import matplotlib.pyplot as plt
    import pandas as pd
except ImportError:
    print("Please install required packages: pip install aiohttp matplotlib pandas")
    exit(1)


CODE_PROMPTS = [
    "def fibonacci(n):",
    "def factorial(n):",
    "def binary_search(arr, target):",
    "def merge_sort(arr):",
    "def quick_sort(arr):",
    "class LinkedList:\n    def __init__(self):",
    "class BinaryTree:\n    def __init__(self, value):",
    "class Stack:\n    def __init__(self):",
    "def read_csv_file(filepath: str) -> pd.DataFrame:",
    "async def fetch_data(url: str, session: aiohttp.ClientSession):",
    """import numpy as np

def calculate_statistics(data: np.ndarray):
""",
    """from typing import List, Optional

class Graph:
    def __init__(self):
        self.nodes = {}
        self.edges = []
    
    def add_node(self, node_id: int):
""",
]


@dataclass
class RequestResult:
    prompt: str
    success: bool
    latency_ms: float
    tokens_generated: int = 0
    tokens_per_second: float = 0.0
    error: Optional[str] = None
    status_code: int = 0


@dataclass
class LoadTestResult:
    total_requests: int
    successful_requests: int
    failed_requests: int
    concurrent_level: int
    total_duration_seconds: float
    latency_mean: float
    latency_median: float
    latency_p50: float
    latency_p90: float
    latency_p95: float
    latency_p99: float
    latency_min: float
    latency_max: float
    latency_std: float
    requests_per_second: float
    tokens_per_second_mean: float
    results: List[RequestResult] = field(default_factory=list)


class LoadTestClient:
    
    def __init__(
        self,
        base_url: str,
        max_new_tokens: int = 64,
        steps: int = 64,
        temperature: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.steps = steps
        self.temperature = temperature
    
    async def check_health(self) -> bool:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/health",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data.get("model_loaded", False)
        except Exception as e:
            print(f"Health check failed: {e}")
        return False
    
    async def make_request(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
    ) -> RequestResult:
        start_time = time.time()
        
        payload = {
            "prompt": prompt,
            "max_new_tokens": self.max_new_tokens,
            "steps": self.steps,
            "temperature": self.temperature,
        }
        
        try:
            async with session.post(
                f"{self.base_url}/generate",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as response:
                latency_ms = (time.time() - start_time) * 1000
                
                if response.status == 200:
                    data = await response.json()
                    return RequestResult(
                        prompt=prompt,
                        success=True,
                        latency_ms=latency_ms,
                        tokens_generated=data.get("num_tokens_generated", 0),
                        tokens_per_second=data.get("tokens_per_second", 0.0),
                        status_code=response.status,
                    )
                else:
                    error_text = await response.text()
                    return RequestResult(
                        prompt=prompt,
                        success=False,
                        latency_ms=latency_ms,
                        error=error_text,
                        status_code=response.status,
                    )
                    
        except asyncio.TimeoutError:
            return RequestResult(
                prompt=prompt,
                success=False,
                latency_ms=(time.time() - start_time) * 1000,
                error="Request timeout",
            )
        except Exception as e:
            return RequestResult(
                prompt=prompt,
                success=False,
                latency_ms=(time.time() - start_time) * 1000,
                error=str(e),
            )
    
    async def run_concurrent_requests(
        self,
        prompts: List[str],
        concurrent: int,
    ) -> List[RequestResult]:
        semaphore = asyncio.Semaphore(concurrent)
        
        async def limited_request(session: aiohttp.ClientSession, prompt: str):
            async with semaphore:
                return await self.make_request(session, prompt)
        
        async with aiohttp.ClientSession() as session:
            tasks = [
                limited_request(session, prompt)
                for prompt in prompts
            ]
            return await asyncio.gather(*tasks)
    
    async def run_load_test(
        self,
        num_requests: int,
        concurrent: int,
        prompts: Optional[List[str]] = None,
    ) -> LoadTestResult:
        prompts = prompts or CODE_PROMPTS
        
        test_prompts = []
        for i in range(num_requests):
            test_prompts.append(prompts[i % len(prompts)])
        
        print(f"\nStarting load test:")
        print(f"  - Total requests: {num_requests}")
        print(f"  - Concurrent level: {concurrent}")
        print(f"  - Max new tokens: {self.max_new_tokens}")
        print(f"  - Diffusion steps: {self.steps}")
        print()
        
        start_time = time.time()
        results = await self.run_concurrent_requests(test_prompts, concurrent)
        total_duration = time.time() - start_time
        
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]
        
        if not successful:
            print("All requests failed!")
            return LoadTestResult(
                total_requests=num_requests,
                successful_requests=0,
                failed_requests=len(failed),
                concurrent_level=concurrent,
                total_duration_seconds=total_duration,
                latency_mean=0,
                latency_median=0,
                latency_p50=0,
                latency_p90=0,
                latency_p95=0,
                latency_p99=0,
                latency_min=0,
                latency_max=0,
                latency_std=0,
                requests_per_second=0,
                tokens_per_second_mean=0,
                results=results,
            )
        
        latencies = [r.latency_ms for r in successful]
        latencies_sorted = sorted(latencies)
        
        def percentile(data: List[float], p: float) -> float:
            k = (len(data) - 1) * p / 100
            f = int(k)
            c = f + 1 if f + 1 < len(data) else f
            return data[f] + (k - f) * (data[c] - data[f]) if c < len(data) else data[f]
        
        return LoadTestResult(
            total_requests=num_requests,
            successful_requests=len(successful),
            failed_requests=len(failed),
            concurrent_level=concurrent,
            total_duration_seconds=total_duration,
            latency_mean=statistics.mean(latencies),
            latency_median=statistics.median(latencies),
            latency_p50=percentile(latencies_sorted, 50),
            latency_p90=percentile(latencies_sorted, 90),
            latency_p95=percentile(latencies_sorted, 95),
            latency_p99=percentile(latencies_sorted, 99),
            latency_min=min(latencies),
            latency_max=max(latencies),
            latency_std=statistics.stdev(latencies) if len(latencies) > 1 else 0,
            requests_per_second=len(successful) / total_duration,
            tokens_per_second_mean=statistics.mean([r.tokens_per_second for r in successful]),
            results=results,
        )


def print_results(result: LoadTestResult):
    print("\n" + "=" * 60)
    print("LOAD TEST RESULTS")
    print("=" * 60)
    
    print(f"\nSummary:")
    print(f"  Total requests:      {result.total_requests}")
    print(f"  Successful:          {result.successful_requests} ({100 * result.successful_requests / result.total_requests:.1f}%)")
    print(f"  Failed:              {result.failed_requests} ({100 * result.failed_requests / result.total_requests:.1f}%)")
    print(f"  Concurrent level:    {result.concurrent_level}")
    print(f"  Total duration:      {result.total_duration_seconds:.2f}s")
    
    print(f"\nLatency (ms):")
    print(f"  Mean:                {result.latency_mean:.2f}")
    print(f"  Median:              {result.latency_median:.2f}")
    print(f"  Std Dev:             {result.latency_std:.2f}")
    print(f"  Min:                 {result.latency_min:.2f}")
    print(f"  Max:                 {result.latency_max:.2f}")
    print(f"  P50:                 {result.latency_p50:.2f}")
    print(f"  P90:                 {result.latency_p90:.2f}")
    print(f"  P95:                 {result.latency_p95:.2f}")
    print(f"  P99:                 {result.latency_p99:.2f}")
    
    print(f"\nThroughput:")
    print(f"  Requests/second:     {result.requests_per_second:.2f}")
    print(f"  Tokens/second (avg): {result.tokens_per_second_mean:.2f}")
    
    print("\n" + "=" * 60)


def save_results(
    result: LoadTestResult,
    output_dir: Path,
    suffix: str = "",
):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"load_test_{timestamp}{suffix}"
    
    summary = {
        "timestamp": timestamp,
        "total_requests": result.total_requests,
        "successful_requests": result.successful_requests,
        "failed_requests": result.failed_requests,
        "concurrent_level": result.concurrent_level,
        "total_duration_seconds": result.total_duration_seconds,
        "latency": {
            "mean_ms": result.latency_mean,
            "median_ms": result.latency_median,
            "std_ms": result.latency_std,
            "min_ms": result.latency_min,
            "max_ms": result.latency_max,
            "p50_ms": result.latency_p50,
            "p90_ms": result.latency_p90,
            "p95_ms": result.latency_p95,
            "p99_ms": result.latency_p99,
        },
        "throughput": {
            "requests_per_second": result.requests_per_second,
            "tokens_per_second_mean": result.tokens_per_second_mean,
        },
    }
    
    json_path = output_dir / f"{base_name}_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {json_path}")
    
    df = pd.DataFrame([
        {
            "prompt": r.prompt[:50] + "..." if len(r.prompt) > 50 else r.prompt,
            "success": r.success,
            "latency_ms": r.latency_ms,
            "tokens_generated": r.tokens_generated,
            "tokens_per_second": r.tokens_per_second,
            "status_code": r.status_code,
            "error": r.error,
        }
        for r in result.results
    ])
    
    csv_path = output_dir / f"{base_name}_details.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved details to {csv_path}")
    
    return json_path, csv_path


def create_plots(
    result: LoadTestResult,
    output_dir: Path,
    suffix: str = "",
):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"load_test_{timestamp}{suffix}"
    
    latencies = [r.latency_ms for r in result.results if r.success]
    
    if not latencies:
        print("No successful requests to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Load Test Results (n={result.total_requests}, concurrent={result.concurrent_level})",
        fontsize=14,
    )
    
    ax1 = axes[0, 0]
    ax1.hist(latencies, bins=30, edgecolor='black', alpha=0.7)
    ax1.axvline(result.latency_mean, color='red', linestyle='--', label=f'Mean: {result.latency_mean:.0f}ms')
    ax1.axvline(result.latency_p95, color='orange', linestyle='--', label=f'P95: {result.latency_p95:.0f}ms')
    ax1.set_xlabel('Latency (ms)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Latency Distribution')
    ax1.legend()
    
    ax2 = axes[0, 1]
    ax2.plot(range(len(latencies)), latencies, alpha=0.7)
    ax2.axhline(result.latency_mean, color='red', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Request Number')
    ax2.set_ylabel('Latency (ms)')
    ax2.set_title('Latency Over Time')
    
    ax3 = axes[1, 0]
    percentiles = ['P50', 'P90', 'P95', 'P99', 'Max']
    values = [
        result.latency_p50,
        result.latency_p90,
        result.latency_p95,
        result.latency_p99,
        result.latency_max,
    ]
    bars = ax3.bar(percentiles, values, color=['green', 'yellow', 'orange', 'red', 'darkred'])
    ax3.set_ylabel('Latency (ms)')
    ax3.set_title('Latency Percentiles')
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{val:.0f}', ha='center', va='bottom', fontsize=10)
    
    ax4 = axes[1, 1]
    ax4.axis('off')
    stats_text = f"""
    Load Test Summary
    
    Total Requests:     {result.total_requests}
    Successful:         {result.successful_requests} ({100*result.successful_requests/result.total_requests:.1f}%)
    Failed:             {result.failed_requests}
    Concurrent Level:   {result.concurrent_level}
    
    Latency Stats (ms)
    
    Mean:               {result.latency_mean:.2f}
    Median:             {result.latency_median:.2f}
    Std Dev:            {result.latency_std:.2f}
    P95:                {result.latency_p95:.2f}
    P99:                {result.latency_p99:.2f}
    
    Throughput
    
    Requests/sec:       {result.requests_per_second:.2f}
    Tokens/sec (avg):   {result.tokens_per_second_mean:.2f}
    """
    ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    plt.tight_layout()
    
    plot_path = output_dir / f"{base_name}_plots.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plots to {plot_path}")
    
    return plot_path


async def run_scalability_test(
    client: LoadTestClient,
    concurrent_levels: List[int],
    requests_per_level: int,
    output_dir: Path,
) -> Dict[int, LoadTestResult]:
    results = {}
    
    print("\n" + "=" * 60)
    print("SCALABILITY TEST")
    print("=" * 60)
    
    for level in concurrent_levels:
        print(f"\nTesting concurrent level: {level}")
        result = await client.run_load_test(
            num_requests=requests_per_level,
            concurrent=level,
        )
        results[level] = result
        print_results(result)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Scalability Analysis', fontsize=14)
    
    levels = list(results.keys())
    
    ax1 = axes[0]
    throughputs = [results[l].requests_per_second for l in levels]
    ax1.plot(levels, throughputs, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Concurrent Requests')
    ax1.set_ylabel('Requests/Second')
    ax1.set_title('Throughput vs Concurrency')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    p50s = [results[l].latency_p50 for l in levels]
    p95s = [results[l].latency_p95 for l in levels]
    p99s = [results[l].latency_p99 for l in levels]
    ax2.plot(levels, p50s, 'g-o', label='P50', linewidth=2)
    ax2.plot(levels, p95s, 'y-o', label='P95', linewidth=2)
    ax2.plot(levels, p99s, 'r-o', label='P99', linewidth=2)
    ax2.set_xlabel('Concurrent Requests')
    ax2.set_ylabel('Latency (ms)')
    ax2.set_title('Latency vs Concurrency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    success_rates = [100 * results[l].successful_requests / results[l].total_requests for l in levels]
    ax3.bar(levels, success_rates, color='green', alpha=0.7)
    ax3.axhline(99, color='red', linestyle='--', alpha=0.5, label='99% threshold')
    ax3.set_xlabel('Concurrent Requests')
    ax3.set_ylabel('Success Rate (%)')
    ax3.set_title('Success Rate vs Concurrency')
    ax3.set_ylim(0, 105)
    ax3.legend()
    
    plt.tight_layout()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"scalability_test_{timestamp}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved scalability plot to {plot_path}")
    
    return results


async def main():
    parser = argparse.ArgumentParser(description="Load test the LLaDA API server")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", "-n", type=int, default=50)
    parser.add_argument("--concurrent", "-c", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--output-dir", "-o", default="./data/load_test_results")
    parser.add_argument("--scalability-test", action="store_true")
    parser.add_argument("--scalability-levels", default="1,2,3,5,7,10")
    
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    
    client = LoadTestClient(
        base_url=args.url,
        max_new_tokens=args.max_tokens,
        steps=args.steps,
    )
    
    print(f"Checking server at {args.url}...")
    is_healthy = await client.check_health()
    
    if not is_healthy:
        print("Server is not healthy or model not loaded!")
        print("Please ensure the server is running and model is loaded.")
        return
    
    print("Server is healthy!")
    
    if args.scalability_test:
        levels = [int(l) for l in args.scalability_levels.split(",")]
        await run_scalability_test(
            client=client,
            concurrent_levels=levels,
            requests_per_level=args.requests,
            output_dir=output_dir,
        )
    else:
        result = await client.run_load_test(
            num_requests=args.requests,
            concurrent=args.concurrent,
        )
        
        print_results(result)
        save_results(result, output_dir)
        create_plots(result, output_dir)


if __name__ == "__main__":
    asyncio.run(main())
