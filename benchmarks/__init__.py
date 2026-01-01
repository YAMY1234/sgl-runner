"""
SGLang Runner - Benchmark 模块

支持的 benchmark 类型:
- longbench_v2: LongBench V2 评测
- gsm8k: GSM8K 数学推理
- gpqa: GPQA 科学问答
- bench_serving: 服务性能测试
- bench_one_batch: 单批次性能测试
"""

from .base import BaseBenchmark
from .longbench import LongBenchV2Benchmark
from .gsm8k import GSM8KBenchmark
from .gpqa import GPQABenchmark
from .bench_serving import BenchServingBenchmark
from .bench_one_batch import BenchOneBatchBenchmark

# Benchmark 类型注册表
BENCHMARK_REGISTRY = {
    "longbench_v2": LongBenchV2Benchmark,
    "gsm8k": GSM8KBenchmark,
    "gpqa": GPQABenchmark,
    "bench_serving": BenchServingBenchmark,
    "bench_one_batch": BenchOneBatchBenchmark,
}


def get_benchmark(benchmark_type: str, config: dict, run_dir, dry_run: bool = False) -> BaseBenchmark:
    """
    根据类型获取 benchmark 实例
    
    Args:
        benchmark_type: benchmark 类型名称
        config: benchmark 配置
        run_dir: 运行结果目录
        dry_run: 是否为 dry run 模式
    
    Returns:
        BaseBenchmark 实例
    """
    if benchmark_type not in BENCHMARK_REGISTRY:
        available = ", ".join(BENCHMARK_REGISTRY.keys())
        raise ValueError(f"未知的 benchmark 类型: {benchmark_type}. 可用类型: {available}")
    
    benchmark_class = BENCHMARK_REGISTRY[benchmark_type]
    return benchmark_class(config, run_dir, dry_run)


__all__ = [
    "BaseBenchmark",
    "LongBenchV2Benchmark",
    "GSM8KBenchmark", 
    "GPQABenchmark",
    "BenchServingBenchmark",
    "BenchOneBatchBenchmark",
    "BENCHMARK_REGISTRY",
    "get_benchmark",
]

